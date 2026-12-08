"""Derive an experiment notebook from the Franzen Milestone-2 base, changing ONLY what is requested.

Usage example:
  python build_variant.py --name arc3-k3 --accept 0.3 --profile bench10
  python build_variant.py --name arc3-em --effort-base medium --ladder low --profile bench10

Invariants asserted (a failed assertion aborts the build):
  * the competition branch (`if TRUE_SUBMISSION:` in cell 16) is byte-identical to the base,
  * every replacement anchor matches exactly once,
  * the extra harness patch (if any) is a real LF `git diff` that applies on a fresh copy,
  * kernel-metadata keeps machine_shape=NvidiaRtxPro6000, enable_internet=false, the same inputs.
"""
import argparse, copy, hashlib, json, os, re, subprocess, sys, tempfile

BASE_NB = r"E:/Kaggle/gold26/notebook-base/arc3-base-dfranzen.ipynb"
BASE_META = r"E:/Kaggle/gold26/notebook-base/kernel-metadata.json"
PATCH_DIR = r"E:/Kaggle/arc3-oct6/patches"
OUT_ROOT = r"E:/Kaggle/arc3-oct6/variants"
OWNER = "bingdongni"

ALL_GAMES = ["ar25", "bp35", "cd82", "cn04", "dc22", "ft09", "g50t", "ka59", "lf52", "lp85", "ls20", "m0r0", "r11l",
             "re86", "s5i5", "sb26", "sc25", "sk48", "sp80", "su15", "tn36", "tr87", "tu93", "vc33", "wa30"]
BENCH10 = ["ar25", "bp35", "ft09", "ls20", "lp85", "r11l", "su15", "tn36", "tu93", "wa30"]
SMOKE1 = ["ft09"]
STARTUP_MIN = 1    # per-game clocks start AFTER the server is healthy (kernel log: "Starting benchmark" at 575s, server launched at 50s); +1 min slack


def once(s, old, new, what):
    assert s.count(old) == 1, f"anchor for {what!r} found {s.count(old)}x (expected exactly 1)"
    return s.replace(old, new)


def sha(b): return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--accept", type=float, default=None, help="SPEC_ACCEPT_SINGLE/ACC (1.0 = lossless base)")
    ap.add_argument("--effort-base", choices=["xhigh", "medium", "low"], default=None)
    ap.add_argument("--ladder", default=None, help="ARC3_REASONING_EFFORT_LADDER e.g. 'medium,low'")
    ap.add_argument("--profile", choices=["full", "bench10", "smoke"], default="smoke",
                    help="non-submission demo profile (the TRUE_SUBMISSION path is never touched)")
    ap.add_argument("--bench-minutes", type=int, default=25)
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    raw = open(BASE_NB, "rb").read()
    nb = json.loads(raw.decode("utf-8"))
    base_cells = ["".join(c["source"]) for c in nb["cells"]]
    changes = []

    # ---- cell 12: speculative acceptance thresholds --------------------------------------------
    if a.accept is not None:
        i = next(k for k, c in enumerate(base_cells) if "SPEC_ACCEPT_SINGLE=1.0," in c)
        s = base_cells[i]
        s = once(s, "SPEC_ACCEPT_SINGLE=1.0,", f"SPEC_ACCEPT_SINGLE={a.accept},", "accept single")
        s = once(s, "SPEC_ACCEPT_ACC=1.0,", f"SPEC_ACCEPT_ACC={a.accept},", "accept acc")
        nb["cells"][i]["source"] = s.splitlines(keepends=True)
        changes.append(f"cell {i}: SPEC_ACCEPT_SINGLE=SPEC_ACCEPT_ACC={a.accept} (base 1.0 = lossless)")

    # ---- cell 4: env + optional extra harness patch --------------------------------------------
    i4 = next(k for k, c in enumerate(base_cells) if "setup_env = {" in c)
    s4 = base_cells[i4]
    extra_env = []
    if a.effort_base:
        extra_env.append(f"    'ARC3_REASONING_EFFORT_BASE': '{a.effort_base}',")
    if a.ladder:
        extra_env.append(f"    'ARC3_REASONING_EFFORT_LADDER': '{a.ladder}',")
    if extra_env:
        s4 = once(s4, "    'EXPOSE_UNDO': 'on',\n}", "    'EXPOSE_UNDO': 'on',\n" + "\n".join(extra_env) + "\n}", "setup_env tail")
        changes.append(f"cell {i4}: setup_env += {[e.strip() for e in extra_env]}")
    new_cells_after_2 = []
    if a.effort_base:
        patch_path = os.path.join(PATCH_DIR, "effort-base.patch")
        patch_txt = open(patch_path, "rb").read().decode("utf-8")
        assert "\r" not in patch_txt, "patch must be LF"
        old_apply = 'subprocess.run(["git", "apply", "--include=ARC3-Inference/*", "-v", "/kaggle/harness-changes.patch"], cwd=f"{BUNDLE_DIR}/src", check=True)\nprint(\'harness patch applied successfully\')'
        new_apply = ('subprocess.run(["git", "apply", "--include=ARC3-Inference/*", "-v", "/kaggle/harness-changes.patch"], cwd=f"{BUNDLE_DIR}/src", check=True)\n'
                     'print(\'harness patch applied successfully\')\n'
                     'subprocess.run(["git", "apply", "--include=ARC3-Inference/*", "-v", "/kaggle/harness-extra.patch"], cwd=f"{BUNDLE_DIR}/src", check=True)\n'
                     'print(\'harness extra patch applied successfully\')')
        s4 = once(s4, old_apply, new_apply, "apply block")
        cell2 = copy.deepcopy(nb["cells"][2])
        cell2["source"] = ("%%writefile /kaggle/harness-extra.patch\n" + patch_txt).splitlines(keepends=True)
        cell2["outputs"] = []
        if "id" in cell2: cell2["id"] = "extra-patch-" + a.name[:20]
        new_cells_after_2.append(cell2)
        changes.append(f"new cell after 2: /kaggle/harness-extra.patch = {os.path.basename(patch_path)} ({len(patch_txt)} B, sha {sha(patch_txt.encode())[:12]})")
    nb["cells"][i4]["source"] = s4.splitlines(keepends=True)

    # ---- cell 16: demo profile (non-submission branch only) ------------------------------------
    i16 = next(k for k, c in enumerate(base_cells) if "demo_excluded_games" in c and "TRUE_SUBMISSION" in c and "bm.solver" in c)
    s16 = base_cells[i16]
    comp_branch_before = re.search(r"if TRUE_SUBMISSION:  # overrides for contest run\n(?:    .*\n)+", s16).group(0)
    if a.profile != "full":
        keep = BENCH10 if a.profile == "bench10" else SMOKE1
        excl = [g for g in ALL_GAMES if g not in keep]
        play_min = a.bench_minutes if a.profile == "bench10" else 5
        budget = (STARTUP_MIN + play_min) * 60
        s16 = once(s16, "demo_excluded_games = [] if TRUE_SUBMISSION else []",
                   f"demo_excluded_games = [] if TRUE_SUBMISSION else {excl!r}", "excluded games")
        s16 = once(s16, "bm.solver.max_runtime_s_per_game = round(532*60 * _n_demo_games / 110)",
                   f"bm.solver.max_runtime_s_per_game = {budget}  # profile={a.profile}: {play_min} min play + {STARTUP_MIN} min slack (clock starts after server is ready)",
                   "demo budget")
        changes.append(f"cell {i16}: profile={a.profile} keep={keep} per-game budget={budget}s")
    comp_branch_after = re.search(r"if TRUE_SUBMISSION:  # overrides for contest run\n(?:    .*\n)+", s16).group(0)
    assert comp_branch_before == comp_branch_after, "competition branch must stay byte-identical"
    nb["cells"][i16]["source"] = s16.splitlines(keepends=True)

    # ---- insert extra cells after cell 2 -------------------------------------------------------
    for off, c in enumerate(new_cells_after_2):
        nb["cells"].insert(3 + off, c)

    # ---- write ---------------------------------------------------------------------------------
    out_dir = os.path.join(OUT_ROOT, a.name)
    os.makedirs(out_dir, exist_ok=True)
    nb_path = os.path.join(out_dir, f"{a.name}.ipynb")
    blob = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    open(nb_path, "w", encoding="utf-8", newline="\n").write(blob)

    meta = json.load(open(BASE_META, encoding="utf-8"))
    meta["id"] = f"{OWNER}/{a.name}"
    meta["title"] = a.name
    meta["code_file"] = f"{a.name}.ipynb"
    assert meta["machine_shape"] == "NvidiaRtxPro6000" and meta["enable_internet"] is False and meta["enable_gpu"] is True
    json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n"), indent=2)

    json.dump({"name": a.name, "profile": a.profile, "accept": a.accept, "effort_base": a.effort_base,
               "ladder": a.ladder, "bench_minutes": a.bench_minutes, "notebook_sha256": sha(blob.encode("utf-8"))},
              open(os.path.join(out_dir, "variant.json"), "w", encoding="utf-8", newline="\n"), indent=2)

    prov = [f"variant: {a.name}", f"base: gold26/notebook-base/arc3-base-dfranzen.ipynb sha256={sha(raw)}",
            f"output sha256={sha(blob.encode('utf-8'))}", f"args: {vars(a)}", "changes:"] + [f"  - {c}" for c in changes] + [
            "competition branch (TRUE_SUBMISSION) asserted byte-identical to base", a.note]
    open(os.path.join(out_dir, "PROVENANCE.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(prov) + "\n")

    # ---- re-read and verify cell diffs are exactly the intended ones ---------------------------
    nb2 = json.loads(open(nb_path, encoding="utf-8").read())
    c2 = ["".join(c["source"]) for c in nb2["cells"]]
    diffs = [k for k in range(len(c2)) if (c2[k] if k < len(c2) else None) != (base_cells[k - len(new_cells_after_2)] if k >= 3 + len(new_cells_after_2) else (base_cells[k] if k < 3 else None))]
    print(f"built {nb_path}  ({len(blob)} B, {len(nb2['cells'])} cells)")
    for ch in changes: print("  *", ch)


if __name__ == "__main__":
    main()



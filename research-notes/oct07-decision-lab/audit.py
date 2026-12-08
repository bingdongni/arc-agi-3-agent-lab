"""CPU-only score, trace, notebook and historical-leaderboard audits."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import itertools
import json
import math
import re
import statistics
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import nbformat
from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
WORKSPACE = ROOT.parent
WHEEL = WORKSPACE / "arc-prize-2026-arc-agi-3/arc_agi_3_wheels/arc_agi-0.9.8-py3-none-any.whl"
WHEEL_SHA = "aeca1663db342e91cb8fc96cf0c83e2fa39db1640bc1298e80a8d522e3af70f3"
FABLE = WORKSPACE / "gold26/notebook-fable/arc3-fable.ipynb"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_game(h: list[int], a: list[int], done: int) -> dict:
    if not h or len(h) != len(a) or type(done) is not int or not 0 <= done <= len(h):
        raise ValueError("invalid score dimensions or completed count")
    if any(type(x) is not int or x < 0 for x in h + a):
        raise ValueError("score counts must be nonnegative integers")
    weights = list(range(1, len(h) + 1))
    scores = [min(115.0, 100.0 * (x / y) ** 2) if i < done and y > 0 else 0.0
              for i, (x, y) in enumerate(zip(h, a))]
    denominator = sum(weights)
    cap = 100.0 * sum(w for w, s in zip(weights, scores) if s > 0) / denominator
    ceiling = 100.0 * sum(w for i, (w, x) in enumerate(zip(weights, h)) if i < done and x > 0) / denominator
    return {"score": min(sum(w * s for w, s in zip(weights, scores)) / denominator, cap),
            "completion_ceiling": ceiling, "level_scores": scores}


def oracle_check() -> dict:
    if digest(WHEEL) != WHEEL_SHA:
        raise ValueError("Official wheel changed; review its scoring implementation first")
    with zipfile.ZipFile(WHEEL) as archive:
        source = archive.read("arc_agi/scorecard.py").decode("utf-8")
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EnvironmentScoreCalculator")
    namespace = {"Optional": Optional, "GameState": Any, "EnvironmentScore": SimpleNamespace}
    # Only the previously reviewed, pure score calculator is executed.
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(WHEEL), "exec"), namespace)
    count = 0
    for baselines in ((10, 12, 15), (10, 0, 15)):
        for done in range(4):
            for actions in itertools.product((0, 1, 10, 40), repeat=3):
                calc = namespace["EnvironmentScoreCalculator"]()
                for k, (h, a) in enumerate(zip(baselines, actions), 1):
                    calc.add_level(k, k <= done, a, h)
                actual = score_game(list(baselines), list(actions), done)["score"]
                if not math.isclose(actual, calc.to_score().score, abs_tol=1e-10):
                    raise ValueError("CPU score disagrees with official calculator")
                count += 1
    return {"wheel_sha256": WHEEL_SHA, "verified_cases": count}


def resampling_sensitivity(values: list[float], seed: int = 61007) -> dict:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(10000, len(arr)))].mean(axis=1)
    return {"mean": float(arr.mean()), "catalog_reweighting_p025_p975": np.quantile(means, [.025, .975]).tolist(),
            "scope": "Resampling of recorded demo games; not an interval for hidden-game performance."}


def analyze_run(path: Path) -> dict:
    raw = read_json(path)
    run = raw["payload"] if "payload" in raw else raw
    if "game_runs" not in run:
        return {"source_path": str(path), "source_sha256": digest(path), "usable": False,
                "reason": "Output is not a game_runs benchmark", "keys": sorted(run)}
    games = run["game_runs"]
    if run.get("n_passes") != 1 or run.get("game_weights") is not None:
        raise ValueError("Audit requires one pass and equal game weights")
    if not games or len({g["game_id"] for g in games}) != len(games):
        raise ValueError("Empty or repeated games")
    rows = []
    issues = []
    for g in games:
        h, a, done, history = g["base_actions_per_level"], g["actions_per_level"], g["levels_completed"], g["history"]
        if len(h) != g["number_of_levels"]:
            raise ValueError("Level and baseline mismatch")
        calc = score_game(h, a, done)
        if not math.isclose(calc["score"], g["final_score"], abs_tol=1e-8):
            raise ValueError(f"Stored score mismatch: {g['game_id']}")
        stamps = [x["wallclock_seconds"] for x in history]
        if any(not math.isfinite(x) or x < 0 for x in stamps):
            raise ValueError("Invalid recorded time")
        if any(x > y + 1e-8 for x, y in zip(stamps, stamps[1:])):
            raise ValueError("Action times move backwards")
        if stamps and stamps[-1] > g["final_wallclock_seconds"] + 1e-8:
            raise ValueError("Action after recorded finish")
        aligned = sum(a) == len(history)
        if not aligned:
            issues.append({"game_id": g["game_id"], "kind": "action/history mismatch", "actions": sum(a), "records": len(history)})
        counts = [x.get("generated_tokens", 0) for x in history] + [g.get("final_generated_tokens", 0)]
        if any(type(x) is not int or x < 0 for x in counts):
            raise ValueError("Malformed recorded tokens")
        tokens = sum(counts)
        match = re.fullmatch(r"tokens=(\d+)", g.get("solver_note", ""))
        note_tokens = int(match.group(1)) if match else None
        if note_tokens is not None and note_tokens != tokens:
            issues.append({"game_id": g["game_id"], "kind": "token counters differ",
                           "history_plus_final": tokens, "solver_note": note_tokens})
        completions = []
        level_tokens = []
        if aligned:
            start = 0
            for k in range(done):
                end = start + a[k]
                if end <= start:
                    issues.append({"game_id": g["game_id"], "kind": "zero-action completed level", "level": k + 1})
                    continue
                completions.append({"level": k + 1, "seconds": history[end - 1]["wallclock_seconds"], "actions": a[k]})
                level_tokens.append({"level": k + 1, "completed": True,
                                     "recorded_tokens": sum(x.get("generated_tokens", 0) for x in history[start:end])})
                start = end
            if done < len(h):
                level_tokens.append({"level": done + 1, "completed": False,
                                     "recorded_tokens_lower_bound": sum(x.get("generated_tokens", 0) for x in history[start:]),
                                     "censoring": "Adaptive budget/failure stop; not assumed noninformative."})
        rows.append({"game_id": g["game_id"], "state": g["state"], "levels": len(h), "done": done,
                     "score": calc["score"], "completion_ceiling": calc["completion_ceiling"],
                     "efficiency_loss": calc["completion_ceiling"] - calc["score"],
                     "recorded_tokens": tokens, "solver_note_tokens": note_tokens,
                     "actions": sum(a), "history_count": len(history), "history_aligned": aligned,
                     "wallclock_seconds": g["final_wallclock_seconds"],
                     "completions": completions, "level_tokens": level_tokens})
    scores = [r["score"] for r in rows]
    ceilings = [r["completion_ceiling"] for r in rows]
    t = np.array([r["recorded_tokens"] for r in rows], dtype=float)
    s = np.array(scores)
    corr = float(np.corrcoef(t, s)[0, 1]) if t.std() > 0 and s.std() > 0 else None
    return {"source_path": str(path), "source_sha256": digest(path), "usable": True,
            "label": run.get("label"), "games": len(games),
            "outer_seconds": (datetime.fromisoformat(run["end_time"]) - datetime.fromisoformat(run["start_time"])).total_seconds(),
            "states": dict(Counter(r["state"] for r in rows)),
            "mean_score": statistics.mean(scores), "completion_ceiling": statistics.mean(ceilings),
            "recoverable_efficiency_loss_at_fixed_completions": statistics.mean(ceilings) - statistics.mean(scores),
            "completed_levels": sum(r["done"] for r in rows), "total_levels": sum(r["levels"] for r in rows),
            "zero_score_games": sum(x == 0 for x in scores),
            "full_games": sum(r["done"] == r["levels"] for r in rows),
            "recorded_tokens": int(t.sum()), "token_score_correlation_descriptive_only": corr,
            "resampling": resampling_sensitivity(scores), "trace_issues": issues, "per_game": rows}


def notebook_audit(path: Path) -> dict:
    nb = read_json(path)
    problems, embedded, code_cells = [], [], 0
    try:
        nbformat.validate(nb)
    except nbformat.ValidationError as exc:
        problems.append({"kind": "notebook schema", "detail": str(exc)[:400]})
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        code_cells += 1
        source = "".join(cell.get("source", []))
        try:
            transformed = TransformerManager().transform_cell(source)
            tree = ast.parse(transformed)
            compile(transformed, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        except SyntaxError as exc:
            problems.append({"cell": i, "line": exc.lineno, "kind": "syntax", "detail": exc.msg})
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Set) and any(isinstance(x, (ast.Dict, ast.List, ast.Set)) for x in node.elts):
                problems.append({"cell": i, "line": node.lineno, "kind": "statically unhashable set member"})
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in {"_FABLE_CORE_SRC", "_FABLE_PATCH_SRC"}:
                    text = ast.literal_eval(node.value)
                    compile(text, name, "exec")
                    embedded.append({"name": name, "bytes": len(text.encode()), "sha256": hashlib.sha256(text.encode()).hexdigest()})
    return {"path": str(path), "sha256": digest(path), "code_cells": code_cells,
            "static_problems": problems, "embedded_python": embedded,
            "scope": "Parsing, compilation, definite literal runtime traps; no serving or gameplay execution."}


def paired_description(left: dict, right: dict) -> dict:
    first = {r["game_id"]: r for r in left["per_game"]}
    second = {r["game_id"]: r for r in right["per_game"]}
    if first.keys() != second.keys():
        raise ValueError("Paired game comparison requires the same recorded roster")
    deltas = [second[g]["score"] - first[g]["score"] for g in sorted(first)]
    return {"games": len(deltas), "mean_score_delta": statistics.mean(deltas),
            "better_equal_worse": [sum(x > 1e-8 for x in deltas), sum(abs(x) <= 1e-8 for x in deltas), sum(x < -1e-8 for x in deltas)],
            "catalog_resampling": resampling_sensitivity(deltas),
            "scope": "One recorded trajectory per configuration/game; no causal or independent-mechanism claim."}


def repair_fable() -> dict:
    nb = read_json(FABLE)
    before_sha = digest(FABLE)
    indices = [i for i, c in enumerate(nb["cells"]) if "_ns = {{" in "".join(c.get("source", []))]
    if len(indices) != 1:
        raise ValueError("Expected exactly one affected Fable installation cell")
    i = indices[0]
    cell = nb["cells"][i]
    original = "".join(cell["source"])
    replacements = {
        'f"agent dir not found: {{_agent_dir}}"': 'f"agent dir not found: {_agent_dir}"',
        '_ns = {{"__name__": "fable_layer_patch", "__file__": str(_patch_path)}}': '_ns = {"__name__": "fable_layer_patch", "__file__": str(_patch_path)}',
        'f"Fable layer did NOT install: {{_result}}"': 'f"Fable layer did NOT install: {_result}"',
        'os.environ.update({{\n': 'os.environ.update({\n',
        '\n}})\nprint(f"taaf.kaggle: fable layer {{_result}}; flags set")': '\n})\nprint(f"taaf.kaggle: fable layer {_result}; flags set")',
    }
    repaired = original
    for old, new in replacements.items():
        if repaired.count(old) != 1:
            raise ValueError("Repair anchor missing or duplicated; refusing broad replacement")
        repaired = repaired.replace(old, new, 1)
    compile(repaired, str(FABLE), "exec")
    # Preserve both embedded algorithm strings exactly; repair only the wrapper.
    def constants(src):
        return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(src).body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in {"_FABLE_CORE_SRC", "_FABLE_PATCH_SRC"}}
    if constants(original) != constants(repaired):
        raise ValueError("Embedded algorithm changed during wrapper repair")
    cell["source"] = repaired if isinstance(cell["source"], str) else repaired.splitlines(keepends=True)
    rendered = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    restored = json.loads(rendered)
    if restored != nb:
        raise ValueError("Notebook serialization did not round-trip")
    # Structured, mechanical JSON transformation; all other fields are preserved.
    FABLE.write_text(rendered, encoding="utf-8")
    return {"path": str(FABLE), "cell": i, "before_sha256": before_sha, "after_sha256": digest(FABLE),
            "replacements": len(replacements), "embedded_algorithm_unchanged": True, "uploaded": False}


def repair_runtime() -> list[dict]:
    paths = [FABLE, WORKSPACE / "gold26/notebook-a-schedule/arc3-a-schedule.ipynb"]
    old = '''# Outside a real submission, stop ~10 min before the wall-clock budget for a graceful exit.
soft_end = None
if not TRUE_SUBMISSION:
    budget = float(getattr(target, "max_runtime_s", 0.0) or 0.0)
    if budget > 0:
        soft_end = datetime.fromtimestamp(NOTEBOOK_START_EPOCH) + timedelta(seconds=budget - min(600.0, budget / 2))'''
    new = '''# Count setup and model loading inside the notebook budget in both modes.
budget = float(getattr(target, "max_runtime_s", 0.0) or 0.0)
if not 0 < budget <= 32400.0:
    raise RuntimeError(f"Invalid notebook wall-clock budget: {budget!r}")
soft_end = datetime.fromtimestamp(NOTEBOOK_START_EPOCH) + timedelta(
    seconds=budget - min(600.0, budget / 2)
)'''
    pending = []
    for path in paths:
        nb = read_json(path)
        matches = [i for i, c in enumerate(nb["cells"]) if old in "".join(c.get("source", []))]
        if len(matches) != 1:
            raise ValueError(f"Exactly one reviewed runtime block required: {path}")
        i = matches[0]
        cell = nb["cells"][i]
        source = "".join(cell["source"])
        if source.count(old) != 1:
            raise ValueError("Duplicated runtime repair anchor")
        repaired = source.replace(old, new, 1)
        compile(repaired, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        cell["source"] = repaired if isinstance(cell["source"], str) else repaired.splitlines(keepends=True)
        rendered = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        if json.loads(rendered) != nb:
            raise ValueError("Notebook serialization changed fields")
        pending.append((path, rendered, digest(path), i))
    records = []
    for path, rendered, before, i in pending:
        path.write_text(rendered, encoding="utf-8")
        records.append({"path": str(path), "cell": i, "before_sha256": before, "after_sha256": digest(path),
                        "setup_counts_in_budget": True, "both_modes_have_soft_deadline": True,
                        "reserve_seconds": 600, "reserve_measured_on_110_games": False, "uploaded": False})
    return records


def repair_clock_origin() -> list[dict]:
    paths = [FABLE, WORKSPACE / "gold26/notebook-a-schedule/arc3-a-schedule.ipynb"]
    pending = []
    for path in paths:
        nb = read_json(path)
        code_indices = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
        first = code_indices[0]
        if not "".join(nb["cells"][first]["source"]).startswith("%%writefile /kaggle/harness-changes.patch"):
            raise ValueError(f"Unexpected first executable cell: {path}")
        indices = [i for i in code_indices if "NOTEBOOK_START_EPOCH = time.time()" in "".join(nb["cells"][i]["source"])]
        if len(indices) != 1:
            raise ValueError("Expected exactly one late clock-origin assignment")
        i = indices[0]
        cell = nb["cells"][i]
        source = "".join(cell["source"])
        changes = {
            "NOTEBOOK_START_TIME = time.time()": "NOTEBOOK_START_TIME = NOTEBOOK_START_EPOCH",
            "NOTEBOOK_START_EPOCH = time.time()": "# NOTEBOOK_START_EPOCH was captured before setup in the first code cell.",
        }
        for old, new in changes.items():
            if source.count(old) != 1:
                raise ValueError("Clock-origin repair anchor missing or duplicated")
            source = source.replace(old, new, 1)
        cell["source"] = source if isinstance(cell["source"], str) else source.splitlines(keepends=True)
        clock = {
            "cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [],
            "source": ["import time\n", "NOTEBOOK_START_EPOCH = time.time()\n"],
        }
        if nb["nbformat"] == 4 and nb["nbformat_minor"] >= 5:
            clock["id"] = "notebook-budget-origin"
        nb["cells"].insert(first, clock)
        nbformat.validate(nb)
        rendered = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        if json.loads(rendered) != nb:
            raise ValueError("Clock repair failed to preserve Notebook JSON")
        pending.append((path, rendered, digest(path)))
    records = []
    for path, rendered, before_sha in pending:
        path.write_text(rendered, encoding="utf-8")
        records.append({"path": str(path), "before_sha256": before_sha, "after_sha256": digest(path),
                        "origin": "first executable cell before patch writes, mount wait and git apply",
                        "later_setup_does_not_reset_epoch": True, "uploaded": False,
                        "platform_pre_cell_overhead_measured": False})
    return records


def repair_clock_cell_schema() -> list[dict]:
    pending = []
    for path in (FABLE, WORKSPACE / "gold26/notebook-a-schedule/arc3-a-schedule.ipynb"):
        nb = read_json(path)
        first = next(c for c in nb["cells"] if c["cell_type"] == "code")
        if (nb["nbformat"] != 4 or nb["nbformat_minor"] >= 5
                or first.get("id") != "notebook-budget-origin"
                or "".join(first["source"]) != "import time\nNOTEBOOK_START_EPOCH = time.time()\n"):
            raise ValueError("Expected the known clock-cell/legacy-schema mismatch")
        del first["id"]
        nbformat.validate(nb)
        rendered = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        if json.loads(rendered) != nb:
            raise ValueError("Clock-cell schema repair did not round-trip")
        pending.append((path, rendered, digest(path), nb["nbformat_minor"]))
    records = []
    for path, rendered, before_sha, minor in pending:
        path.write_text(rendered, encoding="utf-8")
        records.append({"path": str(path), "before_sha256": before_sha, "after_sha256": digest(path),
                        "removed_only": "id on the newly added clock cell", "nbformat_minor": minor,
                        "notebook_schema_validated": True, "uploaded": False})
    return records


def atlas_analysis() -> dict:
    record = read_json(EVIDENCE / "shakeup_atlas_table.json")
    rows = list(csv.DictReader(io.StringIO(record["payload"]["csv"])))
    selected = [r for r in rows if int(r["n_medalists"]) > 0 and r["halves_identical"].lower() == "false" and r["segment"] != "Playground"]
    if len(rows) != 1157 or len(selected) != 351:
        raise ValueError("Atlas sample differs from the version-9 data card")
    def distributions(items):
        result = {"competitions": len(items)}
        for field in ("shakeup", "spearman_all", "kept_frac_top1pct", "medal_zone_kept_frac"):
            values = [float(r[field]) for r in items if r[field] and math.isfinite(float(r[field]))]
            result[field] = {"n": len(values), "p10_median_p90": np.quantile(values, [.1, .5, .9]).tolist()}
        return result
    names = {"santander-customer-transaction-prediction", "home-credit-default-risk", "ashrae-energy-prediction",
             "siim-isic-melanoma-classification", "arc-prize-2025"}
    fields = ("slug", "year", "n_teams", "public_pct", "shakeup", "spearman_all", "size_top1pct", "kept_top1pct",
              "kept_frac_top1pct", "medal_zone_kept_frac", "differing_submission_frac_all")
    return {"source_url": record["source_url"], "all_boards": len(rows),
            "eligible_351": distributions(selected),
            "recent_2024_onward": distributions([r for r in selected if int(r["year"]) >= 2024]),
            "examples": [{k: r[k] for k in fields} for r in selected if r["slug"] in names],
            "limitations": ["Top 1 percent is not the gold cutoff.",
                            "Across-competition quantiles are unweighted descriptive summaries.",
                            "21 special private-evaluation designs remain in the 351-table sample.",
                            "Different selected submissions and ties can change rank movement.",
                            "No ARC-AGI-3 private results exist in this ended-competition table."]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-fable", action="store_true")
    parser.add_argument("--repair-runtime", action="store_true")
    parser.add_argument("--repair-clock-origin", action="store_true")
    parser.add_argument("--repair-clock-cell-schema", action="store_true")
    args = parser.parse_args()
    if sum((args.repair_fable, args.repair_runtime, args.repair_clock_origin, args.repair_clock_cell_schema)) > 1:
        parser.error("Run reviewed repair steps sequentially")
    if args.repair_fable:
        result = repair_fable()
        (ROOT / "fable_repair.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        return
    if args.repair_runtime:
        result = repair_runtime()
        (ROOT / "runtime_repair.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        return
    if args.repair_clock_origin:
        result = repair_clock_origin()
        (ROOT / "clock_origin_repair.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        return
    if args.repair_clock_cell_schema:
        result = repair_clock_cell_schema()
        (ROOT / "clock_cell_schema_repair.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        return
    runs = [analyze_run(WORKSPACE / "arc3-oct6/out/base/benchmark.json")]
    remote = EVIDENCE / "run_arc3-a-schedule.json"
    if remote.is_file():
        runs.append(analyze_run(remote))
    result = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "score_oracle": oracle_check(),
              "runs": runs, "notebooks": [notebook_audit(FABLE), notebook_audit(WORKSPACE / "gold26/notebook-a-schedule/arc3-a-schedule.ipynb")],
              "shakeup": atlas_analysis()}
    if len(runs) == 2 and all(r["usable"] for r in runs):
        result["paired_description"] = paired_description(runs[0], runs[1])
    (ROOT / "audit_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Official score oracle:", result["score_oracle"])
    for run in runs:
        print(json.dumps({k: v for k, v in run.items() if k not in {"per_game", "trace_issues", "resampling"}}, ensure_ascii=True))
        print("Trace issues:", len(run.get("trace_issues", [])))
    for notebook in result["notebooks"]:
        print(notebook["path"], "static problems:", notebook["static_problems"])
    if "paired_description" in result:
        print("Paired description:", result["paired_description"])
    print("Recent shake-up:", result["shakeup"]["recent_2024_onward"])


if __name__ == "__main__":
    main()

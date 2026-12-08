#!/usr/bin/env python3
"""Pre-push self-check for a Kaggle run or competition submission.

Every check here exists because the corresponding mistake is silent: the run
starts, spends GPU hours, and only the post-mortem reveals it. The expensive one
is the wave arithmetic -- `_wave_count = ceil(games / concurrency)`, and the
competition's 110 games share one notebook, so a per-game cap copied from a
25-game run quietly leaves four fifths of the budget unspent.

Usage:
    preflight.py --games 25  [--mode save_and_run|submission]
    preflight.py --games 110 --mode submission
"""
from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ARC = Path("/mnt/e/Kaggle/arc3-gold/src/ARC3-Inference")
sys.path.insert(0, str(ARC))

FAILS: list[str] = []
WARNS: list[str] = []


def ok(label: str, detail: str = "") -> None:
    print(f"[ok  ] {label}{(' -- ' + detail) if detail else ''}")


def fail(label: str, detail: str = "") -> None:
    print(f"[FAIL] {label}{(' -- ' + detail) if detail else ''}")
    FAILS.append(label)


def warn(label: str, detail: str = "") -> None:
    print(f"[warn] {label}{(' -- ' + detail) if detail else ''}")
    WARNS.append(label)


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def plan_budget(games: int, conc: int, exp_min: float, per_game_min: float) -> dict:
    """Pure budget arithmetic, split out so it can be unit-tested.

    ``_wave_count = ceil(games / concurrency)`` is the framework's rule. With one
    notebook shared by all games, a wave that starts late has less time before
    the global deadline, so the window a game actually receives is the smaller of
    its own cap and the whole-budget share.

    The failure this models is silent and expensive: a per-game cap copied from a
    25-game run (1 wave) leaves 4/5 of the budget unspent when the same settings
    meet the competition's 110 games (5 waves).
    """
    waves = math.ceil(games / max(1, conc))
    share = exp_min / waves
    return {
        "waves": waves,
        "share_min": share,
        "effective_min": min(per_game_min, share),
        "wasted_fraction": 0.0 if per_game_min <= share else 1 - share / per_game_min,
    }


def check_wave_math(games: int, conc: int, exp_min: float, per_game_min: float) -> None:
    """The check that saves a whole submission."""
    plan = plan_budget(games, conc, exp_min, per_game_min)
    waves = plan["waves"]
    print(f"\n-- wave arithmetic: games={games} concurrency={conc} waves={waves} --")
    if waves == 1:
        ok("single wave", "every game runs for the whole window")
    else:
        warn("multi-wave run",
             f"{waves} waves; a game started in the last wave only gets "
             f"1/{waves} of the window before the deadline")

    if per_game_min > exp_min:
        fail("per-game cap exceeds the whole-run budget",
             f"PER_GAME_MIN={per_game_min} > EXP_MIN={exp_min}: the scheduler "
             "cannot ever give a game that much")
    elif plan["wasted_fraction"] > 0.05:
        warn("per-game cap looks sized for fewer waves",
             f"PER_GAME_MIN={per_game_min:.0f} vs EXP_MIN/waves="
             f"{plan['share_min']:.0f}; {plan['wasted_fraction']:.0%} of the "
             "declared per-game cap can never be used")
    else:
        ok("per-game cap consistent with the wave budget",
           f"PER_GAME_MIN={per_game_min:.0f} <= EXP_MIN/waves="
           f"{plan['share_min']:.0f}")

    # What each game actually gets, which is what the score depends on.
    print(f"       effective per-game window: {plan['effective_min']:.0f} min"
          f"  (= {plan['effective_min']/60:.2f} h)")
    print(f"       concurrency x budget = {conc * exp_min / 60:.0f} GPU-hours,"
          f" total game-hours {plan['effective_min'] * games / 60:.0f}")
    if games == 110:
        print("       NOTE: the competition plays 110 unseen games, so this is the"
              " budget the eval really runs under.")


def check_competition_path() -> None:
    print("\n-- competition rerun path --")
    nb = ARC.parent / "tufa-arc-agi-framework/src/taaf/kaggle/taaf_kaggle_run.ipynb"
    if not nb.exists():
        fail("notebook template missing", str(nb))
        return
    src = nb.read_text(encoding="utf-8")
    for needle, label in (
        ("bm.games = _competition_games()",
         "rerun swaps in the competition's own environments"),
        ("KAGGLE_IS_COMPETITION_RERUN", "rerun flag honoured"),
        ("gateway did not become ready", "fails fast if the gateway never comes up"),
    ):
        (ok if needle in src else fail)(label)
    # The notebook is JSON, so the assignment appears with escaped quotes.
    if re.search(r'ONLY_RESET_LEVELS\\?"\]\s*=\s*\\?"true', src):
        ok("level-reset-only rule applied")
    else:
        fail("level-reset-only rule applied",
             "competition mode must restrict the agent to level resets")


def check_knobs() -> None:
    print("\n-- knob reachability --")
    script = Path("/mnt/e/Kaggle/arc3-gold/testbed/check_baked_knobs.py")
    if not script.exists():
        warn("check_baked_knobs.py not found")
        return
    proc = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120
    )
    tail = [ln for ln in proc.stdout.splitlines() if "TOTAL" in ln]
    if proc.returncode == 0:
        ok("all tunable knobs reach the kernel", tail[0] if tail else "")
    else:
        fail("some knobs would silently no-op on Kaggle",
             tail[0] if tail else "see check_baked_knobs.py")


def check_model_arm() -> None:
    """Refuse a serving arm that is only half wired.

    Selecting NVFP4 swaps the weights, but the checkpoint needs a vLLM build with
    an FP8-PLE compatibility patch that ships only inside a 7.9 GB OCI image --
    this harness installs vLLM from its own wheelhouse. A run that served FP8
    while its flags claimed NVFP4 would produce numbers nobody could attribute,
    so the arm must be refused rather than silently downgraded.
    """
    print("\n-- serving arm --")
    from inference.framework import kaggle as k

    arm = k.model_arm() or "fp8"
    problems = k.check_model_arm()
    if not problems:
        ok(f"arm {arm!r} is consistent", "no unverified half selected")
        return
    for problem in problems:
        fail(f"serving arm {arm!r} is not runnable as configured", problem)


def check_bundle() -> None:
    print("\n-- embedded Kaggle payload --")
    from inference.framework import kaggle as k

    shell = k.duck_kaggle_setup_command()
    lines = shell.splitlines()
    bodies: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        opener = re.search(r"<<'([A-Z][A-Z0-9]*)'", lines[i])
        if opener:
            name = opener.group(1)
            j = i + 1
            while j < len(lines) and lines[j].strip() != name:
                j += 1
            bodies.append((name, "\n".join(lines[i + 1:j])))
            i = j + 1
        else:
            i += 1
    if not bodies:
        fail("no Python heredoc found in the setup payload")
        return
    for name, body in bodies:
        try:
            compile(body, f"<{name}>", "exec")
        except SyntaxError as exc:
            fail(f"{name} does not compile", str(exc))
            continue
        left = sorted(set(re.findall(r"__[A-Z0-9_]+__", body)))
        if left:
            fail(f"{name} has unsubstituted placeholders", ", ".join(left))
        else:
            ok(f"{name} compiles with no leftover placeholder", f"{len(body)} chars")

    for needle, label in (
        ("assert_expected_cuda_gpu()", "GPU type assertion present"),
        ("Missing attached dataset path(s)", "attachment audit present"),
        ("--max-model-len", "vLLM model length pinned"),
        ("run_profile.json", "run profile written for post-hoc attribution"),
    ):
        (ok if needle in shell else fail)(label)


def check_quota(mode: str, needed_hours: float) -> None:
    print("\n-- quota --")
    try:
        proc = subprocess.run(
            ["bash", "-lc",
             "export PATH=/mnt/e/Kaggle/arc3-gold/.venv/bin:/usr/bin:/bin; "
             "unset KAGGLE_CONFIG_DIR; timeout 60 kaggle quota"],
            capture_output=True, text=True, timeout=90,
        )
    except Exception as exc:  # noqa: BLE001
        warn("could not read quota", repr(exc))
        return
    m = re.search(r"GPU\s+([\d.]+)h\s+([\d.]+)h", proc.stdout)
    if not m:
        warn("quota output not parsed", proc.stdout.strip()[:120])
        return
    used, remaining = float(m.group(1)), float(m.group(2))
    detail = f"used {used}h, remaining {remaining}h; this run needs ~{needed_hours:.1f}h"
    if remaining < needed_hours:
        (fail if mode == "submission" else warn)("insufficient GPU quota", detail)
    else:
        ok("GPU quota sufficient", detail)


def check_output_cap() -> None:
    """Refuse a thinking budget that truncates replies instead of shortening them.

    Measured (2026-09-17): `LOCAL_ANALYZER_MAX_OUTPUT=2048` against ~3,152
    thinking tokens per request drove `finish_reason=length` from 13% to 67% of
    replies. A reply cut off at the cap never reaches its `action(...)` call, so
    the turn is spent for nothing: that run converted 0.70 actions per request
    against 2.36 for the identical config without the cap, cleared 9 levels
    against 19, and scored 1.19 against 2.38 -- a 2x loss from one number, and
    invisible until the transcripts were read by hand.

    0 means "send no max_tokens at all", which is the launcher default and the
    reference configuration. Anything below 4096 sits below the measured thinking
    length, so it is a failure rather than a warning.
    """
    print("\n-- output cap vs measured thinking length --")
    cap = env_int("MAX_OUTPUT", 0)
    if cap == 0:
        ok("MAX_OUTPUT unset or 0 -> no cap is sent (reference configuration)")
        return
    if cap >= 4096:
        ok(f"MAX_OUTPUT={cap} is above the measured ~3,152-token thinking length")
        return
    fail(
        f"MAX_OUTPUT={cap} truncates replies below the measured thinking length",
        "f-verify measured 67% finish_reason=length at 2048 vs 13% uncapped, and "
        "scored 1.19 vs 2.38 on the identical config; use MAX_OUTPUT=0",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=25)
    ap.add_argument("--mode", choices=["save_and_run", "submission"], default="save_and_run")
    ap.add_argument("--conc", type=int, default=None)
    ap.add_argument("--exp-min", type=float, default=None)
    ap.add_argument("--per-game-min", type=float, default=None)
    args = ap.parse_args()

    conc = args.conc or env_int("CONC", 25)
    exp_min = args.exp_min or float(os.environ.get("EXP_MIN", "150") or 150)
    per_game = args.per_game_min or float(os.environ.get("PER_GAME_MIN", "132") or 132)

    print("=" * 92)
    print(f"PREFLIGHT  mode={args.mode}  games={args.games}")
    print("=" * 92)

    check_wave_math(args.games, conc, exp_min, per_game)
    check_competition_path()
    check_knobs()
    check_model_arm()
    check_output_cap()
    check_bundle()
    check_quota(args.mode, exp_min / 60.0 + 0.5)

    print("\n" + "=" * 92)
    print(f"RESULT: {len(FAILS)} failure(s), {len(WARNS)} warning(s)")
    for f in FAILS:
        print(f"  FAIL {f}")
    for w in WARNS:
        print(f"  warn {w}")
    if args.mode == "submission" and FAILS:
        print("\nDo NOT submit with failures outstanding.")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())

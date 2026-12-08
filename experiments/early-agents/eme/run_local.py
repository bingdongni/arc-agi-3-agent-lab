"""Local test runner for the EME architecture.

Plays the public ARC-AGI-3 games (or the built-in mock games when the engine
is not installed) and reports per-game and aggregate statistics. This is the
fast iteration loop for development: no GPU, no Kaggle, no internet required.

Three execution tiers, chosen automatically:

1. **Real engine** — ``arc_agi`` installed *and* ``--env-dir`` points at a
   populated ``environment_files`` directory. Plays the actual public games.
2. **Mock fallback** — ``arc_agi`` missing (typical laptop). Each requested
   game id is transparently served by the test-suite's :class:`MockGame`, so
   the whole EME pipeline still runs end-to-end.
3. **Default mock set** — no ``--env-dir`` and no games given. Runs a small
   fixed set of mock games (maze / key_door / pattern) as a smoke test.

Usage::

    python run_local.py                       # default mock smoke test
    python run_local.py --games ar25 bp35     # specific games (real or mock)
    python run_local.py --with-llm            # use a local vLLM server
    python run_local.py --max-time 300        # cap total wall clock (seconds)
    python run_local.py -v                    # verbose per-action logging
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Make ``src`` importable regardless of the working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.eme_agent import EMEAgent                      # noqa: E402
from src.kaggle_adapter import GameEnvironment          # noqa: E402
from src.scheduler import game_score                    # noqa: E402
from src.types import GameResult                        # noqa: E402

logger = logging.getLogger("eme.run_local")

# Default mock games used when no real environment_files are available. The
# ids embed a type token that LocalGameEnvironment's MockGame fallback parses.
_DEFAULT_MOCK_GAMES = ["mock_maze", "mock_key_door", "mock_pattern"]

_DEFAULT_ENV_DIR = "E:/Kaggle/arc-prize-2026-arc-agi-3/environment_files"


# ──────────────────────────────────────────────────────────────────────────
# Discovery
# ──────────────────────────────────────────────────────────────────────────


def discover_local_games(env_dir: str) -> list:
    """Find all game directories under *env_dir*.

    Returns the immediate sub-directory names (each one is a game in the
    ``environment_files`` layout). When *env_dir* is missing or empty the
    default mock set is returned instead, so the runner always has something
    to play and never crashes on a bare checkout.
    """
    if env_dir and os.path.isdir(env_dir):
        ids = []
        for entry in sorted(os.listdir(env_dir)):
            full = os.path.join(env_dir, entry)
            if os.path.isdir(full):
                ids.append(entry)
        if ids:
            logger.info("Discovered %d real game(s) under %s", len(ids), env_dir)
            return ids
        logger.warning("env_dir %s exists but contains no game sub-directories",
                       env_dir)
    else:
        logger.warning("env_dir %r not found — using default mock games", env_dir)
    return list(_DEFAULT_MOCK_GAMES)


def _has_real_engine(env_dir: str) -> bool:
    """True when ``arc_agi`` is importable and *env_dir* holds real games."""
    try:
        import arc_agi  # type: ignore  # noqa: F401
    except Exception:
        return False
    return bool(env_dir) and os.path.isdir(env_dir) and \
        any(os.path.isdir(os.path.join(env_dir, e)) for e in os.listdir(env_dir))


# ──────────────────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────────────────


def run_local(env_dir: str, game_ids: list = None,
              llm_url: str = None, max_time: float = None,
              verbose: bool = False) -> dict:
    """Run EME locally and return an aggregate results dict.

    Parameters
    ----------
    env_dir:
        ``environment_files`` directory (real engine) or anything falsy to use
        the mock fallback.
    game_ids:
        Explicit list of games to play; discovered from *env_dir* when None.
    llm_url:
        OpenAI-compatible base URL for the modeler. ``None`` forces the
        empirical fallback modeler (no GPU needed).
    max_time:
        Total wall-clock cap in seconds. Overrides the scheduler's 9-hour
        competition budget so a local run stays short.
    verbose:
        Enable DEBUG logging for the EME package.

    Returns
    -------
    dict
        ``{"per_game": [...], "total": {...}, "results": {gid: GameResult}}``.
    """
    logging.getLogger("src").setLevel(logging.DEBUG if verbose else logging.INFO)

    ids = list(game_ids) if game_ids else discover_local_games(env_dir)
    if not ids:
        logger.error("No games to run.")
        return {"per_game": [], "total": {}, "results": {}}

    using_real = _has_real_engine(env_dir)
    logger.info("Running %d game(s) | engine=%s | llm=%s | max_time=%s",
                len(ids), "arc_agi" if using_real else "MockGame",
                llm_url or "empirical-fallback", max_time or "none")

    # ── agent + scheduler configuration ──
    # Scale action caps with the available time budget. In competition each
    # game gets ~294s; locally we scale proportionally so the explorer and
    # fallback can do meaningful work instead of hitting a tiny cap instantly.
    if max_time is not None and len(ids) > 0:
        per_game_est = max_time / len(ids)
    else:
        per_game_est = 294.0  # competition default
    # Explorer: allow ~5 actions/second of budget (fast games do more).
    explorer_max_actions = max(200, int(per_game_est * 5))
    fallback_max_actions = max(200, int(per_game_est * 4))

    agent = EMEAgent(
        llm_base_url=llm_url or "http://localhost:8000/v1",
        model_name="qwen3.8-27b-fp8",
        config={
            "explorer": {"max_actions": explorer_max_actions,
                         "coverage_threshold": 0.85,
                         "stability_window": 30},
            "executor": {"max_actions_per_level": max(300, int(per_game_est * 3))},
            "fallback_max_actions": fallback_max_actions,
            "submission_path": str(_PROJECT_ROOT / "_local_submission.parquet"),
        },
    )
    # Override the run-level budget for local iteration. These are class
    # attributes on BudgetAllocator; setting them on the instance shadows the
    # class value for this run only.
    if max_time is not None:
        agent.scheduler.TOTAL_BUDGET = float(max_time)
        agent.scheduler.SOFT_TIMEOUT = float(max_time)
        agent.scheduler.SAFETY_MARGIN = min(30.0, float(max_time) * 0.1)
        # Scale min/max game budgets so the scheduler does not clamp every
        # game to 60s when the total budget is small (e.g. 600s / 25 games
        # = 24s each, but MIN=60 would force 60s and overshoot the total).
        scaled_min = max(5.0, per_game_est * 0.4)
        scaled_max = max(scaled_min * 2, per_game_est * 2.5)
        agent.scheduler.MIN_GAME_BUDGET = scaled_min
        agent.scheduler.MAX_GAME_BUDGET = scaled_max
        # Disable panic mode for local runs: the 30-min threshold would
        # always trigger when max_time < 1800s, incorrectly capping budgets.
        agent.scheduler.PANIC_REMAINING = 0.0
    agent.scheduler.NUM_GAMES = len(ids)

    # ── build environments ──
    envs = [
        GameEnvironment(gid, mode="local",
                        env_dir=env_dir if using_real else None)
        for gid in ids
    ]

    # ── play ──
    t0 = time.time()
    results: dict[str, GameResult] = agent.run(envs)
    elapsed = time.time() - t0

    # ── aggregate ──
    per_game = []
    total_levels = 0
    score_pairs: list[tuple[int, int]] = []
    for gid in ids:
        r = results.get(gid)
        if r is None:
            per_game.append({"game_id": gid, "levels_completed": 0,
                             "total_levels": 0, "actions": 0, "time": 0.0,
                             "score": 0.0, "status": "missing"})
            continue
        actions = sum(r.actions_per_level.values())
        per_game.append({
            "game_id": gid,
            "levels_completed": int(r.levels_completed),
            "total_levels": int(r.total_levels),
            "actions": int(actions),
            "actions_per_level": dict(r.actions_per_level),
            "time": round(float(r.time_spent), 2),
            "score": round(float(r.score_estimate), 4),
            "model_confidence": round(float(r.model_confidence), 3),
            "status": "win" if r.levels_completed >= max(1, r.total_levels)
                      else "partial" if r.levels_completed > 0 else "stuck",
        })
        total_levels += int(r.levels_completed)
        for lvl_actions in r.actions_per_level.values():
            if lvl_actions > 0:
                score_pairs.append((agent.human_baseline_actions, lvl_actions))

    total = {
        "games": len(ids),
        "games_with_progress": sum(1 for g in per_game if g["levels_completed"] > 0),
        "total_levels": total_levels,
        "elapsed_s": round(elapsed, 2),
        "mean_score": round(sum(g["score"] for g in per_game) / max(1, len(per_game)), 4),
        "aggregate_rhae": round(game_score(score_pairs), 4) if score_pairs else 0.0,
        "engine": "arc_agi" if using_real else "MockGame",
        "llm": bool(llm_url),
    }
    return {"per_game": per_game, "total": total, "results": results}


# ──────────────────────────────────────────────────────────────────────────
# Reporting
# ──────────────────────────────────────────────────────────────────────────


def print_results(results: dict) -> None:
    """Pretty-print a :func:`run_local` result dict to stdout."""
    per_game = results.get("per_game", [])
    total = results.get("total", {})

    print("\n" + "=" * 78)
    print("EME LOCAL RUN RESULTS")
    print("=" * 78)
    header = f"{'GAME':<22}{'LVL':>6}{'ACT':>6}{'TIME':>8}{'SCORE':>8}  STATUS"
    print(header)
    print("-" * 78)
    for g in per_game:
        print(f"{g['game_id']:<22}"
              f"{g.get('levels_completed', 0):>3}/{g.get('total_levels', 0):<2}"
              f"{g.get('actions', 0):>6}"
              f"{g.get('time', 0.0):>8.1f}"
              f"{g.get('score', 0.0):>8.3f}  "
              f"{g.get('status', '?')}")
    print("-" * 78)
    print(f"games={total.get('games', 0)}  "
          f"with_progress={total.get('games_with_progress', 0)}  "
          f"levels={total.get('total_levels', 0)}  "
          f"elapsed={total.get('elapsed_s', 0.0):.1f}s")
    print(f"mean_score={total.get('mean_score', 0.0):.4f}  "
          f"aggregate_rhae={total.get('aggregate_rhae', 0.0):.4f}  "
          f"engine={total.get('engine', '?')}  llm={total.get('llm', False)}")
    print("=" * 78 + "\n")


def _write_json(results: dict, path: str) -> None:
    """Persist results (minus the non-serialisable GameResult objects)."""
    payload = {"per_game": results.get("per_game", []),
               "total": results.get("total", {})}
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Wrote results JSON: %s", path)
    except OSError:
        logger.exception("Could not write results JSON to %s", path)


# ──────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────


def main(argv: list = None) -> int:
    parser = argparse.ArgumentParser(
        description="EME Local Test Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--env-dir", default=_DEFAULT_ENV_DIR,
                        help="environment_files directory (real engine)")
    parser.add_argument("--games", nargs="*", default=None,
                        help="specific game ids to run (default: discover/mock)")
    parser.add_argument("--with-llm", action="store_true",
                        help="use a local vLLM server for the modeler")
    parser.add_argument("--llm-url", default="http://localhost:8000/v1",
                        help="OpenAI-compatible base URL when --with-llm")
    parser.add_argument("--max-time", type=float, default=None,
                        help="total wall-clock cap in seconds")
    parser.add_argument("--json", default=None,
                        help="optional path to write results as JSON")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="enable DEBUG logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        stream=sys.stdout,
    )

    results = run_local(
        env_dir=args.env_dir,
        game_ids=args.games,
        llm_url=args.llm_url if args.with_llm else None,
        max_time=args.max_time,
        verbose=args.verbose,
    )
    print_results(results)
    if args.json:
        _write_json(results, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())

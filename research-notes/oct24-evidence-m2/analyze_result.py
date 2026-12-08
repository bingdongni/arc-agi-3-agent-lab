from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import statistics
from pathlib import Path

SCORE_RE = re.compile(
    r"^\s+([a-z0-9]{4}-[a-z0-9]{8}): score=([0-9.]+), "
    r"levels=([0-9.]+)/([0-9.]+), actions=([0-9]+), tokens=([0-9]+)\s*$",
    re.MULTILINE,
)


def experiment_rows(output_dir: Path) -> list[dict]:
    rows = []
    for path in output_dir.rglob("*.log"):
        text = path.read_text(encoding="utf-8", errors="replace")
        found = [
            {
                "game": match.group(1),
                "score": float(match.group(2)),
                "levels": float(match.group(3)),
                "total_levels": float(match.group(4)),
                "actions": int(match.group(5)),
                "tokens": int(match.group(6)),
            }
            for match in SCORE_RE.finditer(text)
        ]
        if len(found) >= 25 and len({row["game"] for row in found[-25:]}) == 25:
            rows = found[-25:]
            break
    if len(rows) != 25:
        raise RuntimeError(f"Could not find final 25-game score table under {output_dir}")
    return rows


def evidence_audit(output_dir: Path) -> dict:
    events = {}
    transitions = 0
    databases = sorted(output_dir.rglob("*.evidence.sqlite"))
    for path in databases:
        connection = sqlite3.connect(path)
        try:
            transitions += int(
                connection.execute("SELECT COUNT(*) FROM transitions").fetchone()[0]
            )
            for kind, count in connection.execute(
                "SELECT kind, COUNT(*) FROM events GROUP BY kind"
            ):
                events[kind] = events.get(kind, 0) + int(count)
        finally:
            connection.close()
    return {
        "databases": len(databases),
        "transitions": transitions,
        "events": events,
        "bytes": sum(path.stat().st_size for path in databases),
    }


def paired_bootstrap(
    differences: list[float],
    *,
    seed: int = 20261024,
    draws: int = 50000,
) -> dict:
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        sample = [differences[rng.randrange(len(differences))] for _ in differences]
        means.append(statistics.mean(sample))
    means.sort()
    return {
        "mean": statistics.mean(differences),
        "ci95_low": means[int(0.025 * draws)],
        "ci95_high": means[int(0.975 * draws) - 1],
        "probability_gt_zero": sum(value > 0 for value in means) / draws,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--control",
        default="D:/Kaggle/arc3-evidence-m2-v1/control_reference.json",
    )
    parser.add_argument(
        "--result",
        default="D:/Kaggle/arc3-evidence-m2-v1/evidence_result.json",
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    control = json.loads(Path(args.control).read_text(encoding="utf-8"))
    control_by_game = {row["game"]: row for row in control["rows"]}
    rows = experiment_rows(output_dir)
    if {row["game"] for row in rows} != set(control_by_game):
        raise RuntimeError("Experiment and control game sets differ")

    paired = []
    for row in rows:
        baseline = control_by_game[row["game"]]
        paired.append(
            {
                "game": row["game"],
                "control": baseline["score"],
                "experiment": row["score"],
                "difference": row["score"] - baseline["score"],
                "action_delta": row["actions"] - baseline["actions"],
                "token_delta": row["tokens"] - baseline["tokens"],
            }
        )
    differences = [row["difference"] for row in paired]
    experiment_mean = statistics.mean(row["score"] for row in rows)
    result = {
        "experiment": {
            "mean_score": experiment_mean,
            "total_levels": sum(row["levels"] for row in rows),
            "total_actions": sum(row["actions"] for row in rows),
            "total_tokens": sum(row["tokens"] for row in rows),
            "rows": rows,
        },
        "control": {
            "mean_score": control["mean_score"],
            "total_levels": control["total_levels"],
            "total_actions": control["total_actions"],
            "total_tokens": control["total_tokens"],
        },
        "paired_difference": paired_bootstrap(differences),
        "mean_delta": experiment_mean - control["mean_score"],
        "level_delta": sum(row["levels"] for row in rows) - control["total_levels"],
        "action_delta": sum(row["actions"] for row in rows) - control["total_actions"],
        "token_delta": sum(row["tokens"] for row in rows) - control["total_tokens"],
        "evidence": evidence_audit(output_dir),
        "paired_games": paired,
    }
    Path(args.result).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "mean_delta",
                    "paired_difference",
                    "level_delta",
                    "action_delta",
                    "token_delta",
                    "evidence",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )
    print(f"wrote {args.result}")


if __name__ == "__main__":
    main()

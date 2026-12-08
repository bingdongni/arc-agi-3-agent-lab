"""CPU-only descriptive audits; never interprets public runs as hidden-set proof."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
RUN_NAMES = ("taaf-arc3-c-conc25", "taaf-arc3-e-full", "taaf-arc3-f-verify")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_game(baselines: list[int], actions: list[int], completed: int) -> dict:
    if not baselines or len(actions) != len(baselines):
        raise ValueError("baseline and action arrays must have the same nonzero length")
    if type(completed) is not int or not 0 <= completed <= len(baselines):
        raise ValueError("invalid completed-level count")
    if any(type(x) is not int or x < 0 for x in baselines + actions):
        raise ValueError("action counts must be nonnegative integers")
    weights = list(range(1, len(baselines) + 1))
    total_weight = sum(weights)
    level_scores = [min(115.0, 100.0 * (h / a) ** 2) if i < completed and a > 0 else 0.0
                    for i, (h, a) in enumerate(zip(baselines, actions))]
    positive_weight = sum(w for w, s in zip(weights, level_scores) if s > 0)
    realized_cap = 100.0 * positive_weight / total_weight
    completion_ceiling = 100.0 * sum(w for i, (w, h) in enumerate(zip(weights, baselines))
                                   if i < completed and h > 0) / total_weight
    return {
        "score": min(sum(w * s for w, s in zip(weights, level_scores)) / total_weight, realized_cap),
        "completion_ceiling": completion_ceiling,
        "level_scores": level_scores,
    }


def ranking_rows(rows: list[dict]) -> list[dict]:
    return [dict(x, rank=x.get("rank", i)) for i, x in enumerate(rows, 1)]


def tie_at_cutoff(rows: list[dict], k: int) -> bool:
    if not 0 < k < len(rows):
        return True
    return float(rows[k - 1]["score"]) == float(rows[k]["score"])


def retention(public: list[dict], private: list[dict], k: int) -> dict:
    if type(k) is not int or k <= 0 or len(public) < k or len(private) < k:
        raise ValueError("top-k retention requires both lists to cover k")
    old = {x["teamId"] for x in public[:k]}
    new = {x["teamId"] for x in private[:k]}
    return {"k": k, "retained": len(old & new), "retained_fraction": len(old & new) / k,
            "public_boundary_tie": tie_at_cutoff(public, k),
            "private_boundary_tie": tie_at_cutoff(private, k)}


def matching_rows(left: list[dict], right: list[dict]) -> bool:
    return len(left) == len(right) and all(a["teamId"] == b["teamId"] and
        float(a["score"]) == float(b["score"]) for a, b in zip(left, right))


def analyze_history(history_path: Path) -> dict:
    slug = history_path.stem.removeprefix("history_")
    original = read_json(history_path)["payload"]
    verification = read_json(EVIDENCE / f"verify_{slug}.json")["payload"]
    public = sorted((x for x in original["public"] if x["rank"] > 0), key=lambda x: x["rank"])
    public_api = verification["public"]["response"]["submissions"]
    private = ranking_rows(verification["private"]["response"]["submissions"])
    reasons = []
    if not matching_rows(public[:len(public_api)], public_api):
        reasons.append("public CSV differs from explicit override_public=True response")
    if not matching_rows(original["private"][:len(private)], private):
        reasons.append("private snapshot differs from fresh default-private response")
    if len({float(x["score"]) for x in public}) <= 1:
        reasons.append("public scores are constant; ordering cannot measure shake-up")
    if matching_rows(public_api, private):
        reasons.append("public and private API rows identical; archive ambiguity not resolved")
    if len({x["teamId"] for x in public}) != len(public):
        reasons.append("duplicate public team IDs")
    if len({x["teamId"] for x in private}) != len(private):
        reasons.append("duplicate private team IDs")
    result = {"competition": slug, "public_team_count": len(public),
              "unranked_csv_rows_excluded": len(original["public"]) - len(public), "private_rows_available": len(private),
              "excluded": bool(reasons), "exclusion_reasons": reasons}
    if reasons:
        return result
    public_ranks = {x["teamId"]: x["rank"] for x in public}
    result["top20_retention"] = retention(public, private, 20)
    result["top100_retention"] = retention(public, private, 100)
    # This is a formula-based rank threshold, not an enumeration of awarded medals.
    proxy = 10 + len(public) // 500 if len(public) >= 1000 else None
    result["gold_formula_proxy_retention"] = retention(public, private, proxy) if proxy is not None else None
    result["private_winner_public_rank"] = public_ranks.get(private[0]["teamId"])
    result["private_top20_public_ranks"] = [public_ranks.get(x["teamId"]) for x in private[:20]]
    result["scope"] = "Exact top-k set overlap at retrieved cutoffs; no full-board rank correlation or population prevalence."
    return result


def analyze_run(path: Path) -> dict:
    run = read_json(path)
    games = run["game_runs"]
    if run.get("game_weights") is not None or run.get("n_passes") != 1:
        raise ValueError("this audit requires uniform weights and one pass; do not pool repeat runs")
    if not games or len({x["game_id"] for x in games}) != len(games):
        raise ValueError("empty run or repeated game IDs")
    rows = []
    mismatches = []
    for game in games:
        if game["number_of_levels"] != len(game["base_actions_per_level"]):
            raise ValueError(f"level/baseline length mismatch: {game['game_id']}")
        scored = score_game(game["base_actions_per_level"], game["actions_per_level"], game["levels_completed"])
        if game["final_score"] is None or not math.isclose(scored["score"], game["final_score"], abs_tol=1e-8):
            mismatches.append(game["game_id"])
        tokens = sum(x["generated_tokens"] for x in game["history"]) + game["final_generated_tokens"]
        if tokens < 0:
            raise ValueError("negative generated-token count")
        rows.append({"game_id": game["game_id"], "state": game["state"],
                     "levels_completed": game["levels_completed"], "total_levels": game["number_of_levels"],
                     "actions": sum(game["actions_per_level"]), "score": scored["score"],
                     "completion_ceiling": scored["completion_ceiling"], "recorded_generated_tokens": tokens,
                     "history_records": len(game["history"]),
                     "elapsed_game_seconds": game["final_wallclock_seconds"]})
    scores = [x["score"] for x in rows]
    ceilings = [x["completion_ceiling"] for x in rows]
    token_total = sum(x["recorded_generated_tokens"] for x in rows)
    return {
        "label": run["label"], "source_path": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "games": len(rows), "states": dict(Counter(x["state"] for x in rows)),
        "score_mismatches": mismatches, "mean_score": statistics.mean(scores),
        "completion_ceiling_mean": statistics.mean(ceilings),
        "efficiency_gap_below_completion_ceiling": statistics.mean(ceilings) - statistics.mean(scores),
        "zero_score_games": sum(x == 0 for x in scores),
        "fully_completed_games": sum(x["levels_completed"] == x["total_levels"] for x in rows),
        "levels_completed": sum(x["levels_completed"] for x in rows),
        "total_levels": sum(x["total_levels"] for x in rows),
        "top5_score_share": sum(sorted(scores, reverse=True)[:5]) / sum(scores) if sum(scores) else None,
        "outer_elapsed_seconds": (datetime.fromisoformat(run["end_time"]) - datetime.fromisoformat(run["start_time"])).total_seconds(),
        "recorded_generated_tokens": token_total,
        "zero_score_token_fraction": sum(x["recorded_generated_tokens"] for x in rows if x["score"] == 0) / token_total if token_total else None,
        "limitations": ["Different configurations and time budgets; not independent repetitions of one policy.",
                        "Cancellation metadata cannot by itself distinguish an error from budget expiry.",
                        "Token totals may omit no-action reasoning; waiting times are not GPU compute times.",
                        "Zero-score token fractions are hindsight descriptions, not an early stopping predictor.",
                        "Public demonstration-set outcomes do not identify hidden-set performance."],
        "per_game": rows,
    }


def evidence_inventory() -> dict:
    records = []
    for path in sorted(EVIDENCE.glob("*.json")):
        record = read_json(path)
        encoded = json.dumps(record["payload"], ensure_ascii=False, indent=2, default=str)
        actual = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        records.append({"file": path.name, "source_url": record["source_url"],
                        "retrieved_at_utc": record["retrieved_at_utc"],
                        "payload_sha256": record["payload_sha256"], "hash_matches": actual == record["payload_sha256"]})
    return {"snapshots": len(records), "invalid_hashes": [x["file"] for x in records if not x["hash_matches"]],
            "sources": records}


def main() -> None:
    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "history": [analyze_history(p) for p in sorted(EVIDENCE.glob("history_*.json"))],
        "runs": [analyze_run(ROOT.parent / "arc3-gold" / "runs" / name / "kaggle_output" / "benchmark.json") for name in RUN_NAMES],
        "inventory": evidence_inventory(),
    }
    if results["inventory"]["invalid_hashes"] or any(x["score_mismatches"] for x in results["runs"]):
        raise RuntimeError("Evidence hash or score mismatch; refusing to publish an analysis result")
    target = ROOT / "analysis_results.json"
    target.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    for result in results["history"]:
        print(json.dumps(result, ensure_ascii=True))
    for result in results["runs"]:
        print(json.dumps({k: v for k, v in result.items() if k not in ("per_game", "limitations")}, ensure_ascii=True))
    print(f"Evidence integrity: {results['inventory']['snapshots']} snapshots, invalid={results['inventory']['invalid_hashes']}")
    print(target)


if __name__ == "__main__":
    main()

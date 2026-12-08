import ast
import itertools
import json
from types import SimpleNamespace
from typing import Any, Optional
import zipfile

import pytest

import analyze_evidence as audit


def test_scoring_caps_apply_after_square_and_after_aggregation():
    result = audit.score_game([10, 10, 10], [5, 5, 0], 2)
    assert result["level_scores"] == [115.0, 115.0, 0.0]
    assert result["score"] == 50.0
    assert result["completion_ceiling"] == 50.0
    assert audit.score_game([10], [20], 1)["score"] == 25.0
    assert audit.score_game([10], [5], 1)["score"] == 100.0


def test_scoring_ignores_unsolved_level_and_does_not_reward_zero_actions():
    assert audit.score_game([10, 20], [10, 1], 0)["score"] == 0
    assert audit.score_game([10, 20], [10, 0], 2)["score"] == pytest.approx(100 / 3)
    assert audit.score_game([10, 20], [10, 0], 1)["score"] == audit.score_game([10, 20], [10, 999], 1)["score"]


def test_zero_baseline_level_cannot_contribute_to_completion_ceiling():
    result = audit.score_game([10, 0], [10, 10], 2)
    assert result["completion_ceiling"] == pytest.approx(100 / 3)
    assert result["score"] == pytest.approx(100 / 3)


@pytest.mark.parametrize("baselines,actions,completed", [
    ([], [], 0), ([10], [], 0), ([10], [1], -1), ([10], [1], 2),
    ([10], [1], True), ([10], [-1], 1), ([10.0], [1], 1), ([10], [False], 1),
])
def test_scoring_rejects_malformed_inputs(baselines, actions, completed):
    with pytest.raises(ValueError):
        audit.score_game(baselines, actions, completed)


def test_action_efficiency_monotonicity_and_completion_ceiling():
    for completed in range(4):
        for actions in itertools.product((1, 10, 40), repeat=3):
            result = audit.score_game([10, 12, 15], list(actions), completed)
            larger = audit.score_game([10, 12, 15], [x + 1 for x in actions], completed)
            assert 0 <= result["score"] <= result["completion_ceiling"] <= 100
            assert larger["score"] <= result["score"]


def test_top_k_retention_preserves_tie_warning():
    old = [{"teamId": 1, "score": "1"}, {"teamId": 2, "score": ".5"}, {"teamId": 3, "score": ".5"}]
    new = [{"teamId": 3, "score": "1"}, {"teamId": 2, "score": ".8"}, {"teamId": 1, "score": ".6"}]
    result = audit.retention(old, new, 2)
    assert result["retained"] == 1
    assert result["public_boundary_tie"]
    assert not result["private_boundary_tie"]
    for k in (0, -1, True, 1.5, 4):
        with pytest.raises(ValueError):
            audit.retention(old, new, k)


def test_unranked_csv_rows_do_not_corrupt_public_api_verification(tmp_path, monkeypatch):
    public = [{"teamId": i, "rank": i, "score": str(300 - i)} for i in range(1, 201)]
    unranked = {"teamId": 999, "rank": 0, "score": "0"}
    private = [{"teamId": i, "rank": 201 - i, "score": str(i)} for i in range(200, 0, -1)]
    history = tmp_path / "history_example.json"
    history.write_text(json.dumps({"payload": {"public": public + [unranked], "private": private}}), encoding="utf-8")
    verification = {"payload": {"public": {"response": {"submissions": public}},
                                "private": {"response": {"submissions": private}}}}
    (tmp_path / "verify_example.json").write_text(json.dumps(verification), encoding="utf-8")
    monkeypatch.setattr(audit, "EVIDENCE", tmp_path)
    result = audit.analyze_history(history)
    assert not result["excluded"]
    assert result["unranked_csv_rows_excluded"] == 1
    assert result["top20_retention"]["retained"] == 0
    assert result["private_winner_public_rank"] == 200


def test_all_stored_scores_match_recomputation():
    for name in audit.RUN_NAMES:
        path = audit.ROOT.parent / "arc3-gold" / "runs" / name / "kaggle_output" / "benchmark.json"
        result = audit.analyze_run(path)
        assert result["games"] == 25
        assert result["score_mismatches"] == []


def test_score_matches_actual_official_wheel_calculator():
    path = audit.ROOT.parent / "arc-prize-2026-arc-agi-3" / "arc_agi_3_wheels" / "arc_agi-0.9.8-py3-none-any.whl"
    with zipfile.ZipFile(path) as archive:
        tree = ast.parse(archive.read("arc_agi/scorecard.py").decode("utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EnvironmentScoreCalculator")
    # Extract only the already-reviewed pure calculator; no imports or API setup.
    namespace = {"Optional": Optional, "GameState": Any, "EnvironmentScore": SimpleNamespace}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    calculator_type = namespace["EnvironmentScoreCalculator"]
    for completed in range(4):
        for actions in itertools.product((0, 1, 10, 40), repeat=3):
            calculator = calculator_type()
            for i, (h, a) in enumerate(zip((10, 12, 15), actions), 1):
                calculator.add_level(i, i <= completed, a, h)
            expected = calculator.to_score().score
            actual = audit.score_game([10, 12, 15], list(actions), completed)["score"]
            assert actual == pytest.approx(expected)


def test_stored_evidence_payload_hashes():
    assert audit.evidence_inventory()["invalid_hashes"] == []

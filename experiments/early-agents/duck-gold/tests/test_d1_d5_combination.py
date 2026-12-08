"""Local combination rehearsal: verify D1-D5 all-on doesn't crash.

This is a Windows-runnable smoke test that:
1. Sets all D1-D5 flags on
2. Reloads prompts.py to verify addenda load correctly
3. Verifies all D1-D5 tools are registered in the sandbox
4. Verifies zero-downside when all flags off
"""
import os
import sys
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gold-baseline-dataset" / "stage" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))


def test_all_d1_d5_flags_on_prompts_load():
    """All D1-D5 flags ON: prompts.py should load with all addenda."""
    flags = {
        "ARC_GOLD_D2_CERTIFY": "1",
        "ARC_GOLD_D3_BUDGET": "1",
        "ARC_GOLD_D4_MEMORY": "1",
        "ARC_GOLD_D5_GOAL_PROCEDURE": "1",
        "ARC_GOLD_SCHEMA_TOOLS": "1",
        "ARC_GOLD_VERIFY_MODEL": "1",
    }
    old_values = {}
    for key, val in flags.items():
        old_values[key] = os.environ.get(key)
        os.environ[key] = val
    try:
        from inference.agent import prompts
        importlib.reload(prompts)
        # Verify all addenda are present
        assert "certify_model" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D2 missing"
        assert "log_note" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D4 missing"
        assert "suggest_info_gain_probe" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D5 missing"
        assert "run_backtest" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "Schema tools missing"
        assert "Certification workflow" in prompts.PYTHON_ADDENDUM, "D2 guidance missing"
        assert "Memory workflow" in prompts.PYTHON_ADDENDUM, "D4 guidance missing"
        assert "Goal-procedure workflow" in prompts.PYTHON_ADDENDUM, "D5 guidance missing"
    finally:
        for key, old_val in old_values.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val
        # Reload to restore default state
        from inference.agent import prompts
        importlib.reload(prompts)


def test_all_d1_d5_flags_off_zero_downside():
    """All D1-D9 flags OFF: prompts.py should have NO D-layer addenda."""
    flags = [
        "ARC_GOLD_D2_CERTIFY",
        "ARC_GOLD_D3_BUDGET",
        "ARC_GOLD_D4_MEMORY",
        "ARC_GOLD_D5_GOAL_PROCEDURE",
        "ARC_GOLD_D6_RETAINED_REASONING",
        "ARC_GOLD_D7_AUTO_LOG",
        "ARC_GOLD_D8_LRE_SCORING",
        "ARC_GOLD_D9_TYPED_RECORDS",
    ]
    old_values = {}
    for key in flags:
        old_values[key] = os.environ.get(key)
        # Explicitly set to "0" (popping alone won't disable flags that default to "1").
        os.environ[key] = "0"
    try:
        from inference.agent import prompts
        importlib.reload(prompts)
        # Verify NO D1-D5 addenda
        assert "certify_model" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D2 leaked"
        assert "log_note" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D4 leaked"
        assert "suggest_info_gain_probe" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D5 leaked"
        assert "Certification workflow" not in prompts.PYTHON_ADDENDUM, "D2 guidance leaked"
        assert "Memory workflow" not in prompts.PYTHON_ADDENDUM, "D4 guidance leaked"
        assert "Goal-procedure workflow" not in prompts.PYTHON_ADDENDUM, "D5 guidance leaked"
    finally:
        for key, old_val in old_values.items():
            if old_val is not None:
                os.environ[key] = old_val
        from inference.agent import prompts
        importlib.reload(prompts)


def test_goal_inference_module_loads_with_d5():
    """goal_inference.py should load with D5 enabled."""
    os.environ["ARC_GOLD_D5_GOAL_PROCEDURE"] = "1"
    try:
        from inference.agent import goal_inference
        importlib.reload(goal_inference)
        assert goal_inference.is_d5_enabled() is True
        assert hasattr(goal_inference, "suggest_info_gain_probe")
        assert hasattr(goal_inference, "verify_goal_function")
        assert hasattr(goal_inference, "check_goal_procedure")
    finally:
        os.environ.pop("ARC_GOLD_D5_GOAL_PROCEDURE", None)
        from inference.agent import goal_inference
        importlib.reload(goal_inference)


def test_d5_info_gain_probe_with_real_step_fns():
    """D5 info-gain probe with realistic step functions."""
    from inference.agent.goal_inference import suggest_info_gain_probe
    # Two hypotheses: H1 says UP moves player, H2 says UP does nothing
    src_h1 = """
def step_fn(before_ascii, action):
    lines = before_ascii.split('\\n')
    if action == 'UP' and len(lines) > 1:
        # H1: player moves up (swap first two chars of first two lines)
        if len(lines[0]) > 0 and len(lines[1]) > 0:
            row0 = list(lines[0])
            row1 = list(lines[1])
            row0[0], row1[0] = row1[0], row0[0]
            lines[0] = ''.join(row0)
            lines[1] = ''.join(row1)
    return '\\n'.join(lines)
"""
    src_h2 = """
def step_fn(before_ascii, action):
    # H2: action has no effect
    return before_ascii
"""
    result = suggest_info_gain_probe(
        [src_h1, src_h2],
        "AB\nCD\nEF",
        ["UP", "DOWN", "LEFT", "RIGHT"],
    )
    assert result["suggested_action"] is not None
    assert result["disagreement_count"] > 0
    # UP should have disagreement (H1 changes grid, H2 doesn't)
    assert "UP" in result["predictions"]


def test_sandbox_bootstrap_d5_tool_registered():
    """Verify D5 tool is registered in sandbox bootstrap string."""
    from inference.agent.python_tool_sandbox import _SANDBOX_BOOTSTRAP
    assert "suggest_info_gain_probe" in _SANDBOX_BOOTSTRAP, "D5 tool not in sandbox bootstrap"
    assert "runtime_globals[\"suggest_info_gain_probe\"]" in _SANDBOX_BOOTSTRAP, "D5 tool not registered"


if __name__ == "__main__":
    tests = [
        test_all_d1_d5_flags_on_prompts_load,
        test_all_d1_d5_flags_off_zero_downside,
        test_goal_inference_module_loads_with_d5,
        test_d5_info_gain_probe_with_real_step_fns,
        test_sandbox_bootstrap_d5_tool_registered,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

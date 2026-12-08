"""Tests for code_gen_agent.py v3 (vLLM + Qwen3.6-27B)."""
import sys
import os
import json
import tempfile
import code_gen_agent as codegen_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(__file__))

from code_gen_agent import (
    format_grid_ascii, segment_layer, ARC_COLOR_CHARS,
    to_model_action, to_engine_action, to_model_actions,
    normalize_valid_actions, LLMConfig, LLMInterface,
    PYTHON_TOOL_DEFINITION, CodeGenAgent, parse_tool_calls,
    SYSTEM_PROMPT, ENGINE_TO_MODEL, MODEL_TO_ENGINE, GameSession,
    _clone_agent_for_game, CONCURRENCY, TOTAL_RUNTIME_SECONDS,
    _effective_game_timeout, _runtime_deadline,
    _competition_operation_mode,
    _trim_request_messages,
    _estimate_tokens,
    _format_action_display,
)


def _generation_result(content="", tool_calls=None, reasoning="", **kwargs):
    return codegen_module.LLMGenerationResult(
        content=content,
        tool_calls=list(tool_calls or []),
        reasoning_content=reasoning,
        **kwargs,
    )


def test_import():
    """Test 1: All v3 exports available."""
    assert PYTHON_TOOL_DEFINITION is not None
    print("Test 1 (Import): PASSED")


def test_format_grid():
    """Test 2: format_grid_ascii works."""
    grid = [[0, 1, 2], [3, 4, 5]]
    result = format_grid_ascii(grid)
    assert "W" in result and "w" in result
    print("Test 2 (format_grid_ascii): PASSED")


def test_segmentation():
    """Test 3: segment_layer works."""
    simple_grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 2, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    seg = segment_layer(simple_grid)
    assert len(seg["nodes"]) >= 2
    print(f"Test 3 (segment_layer): PASSED ({len(seg['nodes'])} nodes)")


def test_segmentation_includes_background_and_translation_invariant_hash():
    grid = [[0] * 12 for _ in range(12)]
    grid[1][1] = grid[1][2] = 1
    grid[8][8] = grid[8][9] = 1
    seg = segment_layer(grid)
    assert {node["color"] for node in seg["nodes"]} == {"W", "w"}
    ones = [node for node in seg["nodes"] if node["color"] == "w"]
    assert len(ones) == 2
    assert ones[0]["hash"] == ones[1]["hash"]
    print("Test 3a (exact background and translated hash): PASSED")


def test_segmentation_adjacency_is_exact_shared_edge():
    seg = segment_layer([[1, 0, 2]])
    assert seg["adjacency_list"] == [[0, 1], [1, 2]]
    assert [0, 2] not in seg["adjacency_list"]

    diagonal = segment_layer([[1, 0], [0, 1]])
    one_ids = [node["id"] for node in diagonal["nodes"] if node["color"] == "w"]
    assert len(one_ids) == 2
    assert sorted(one_ids) not in diagonal["adjacency_list"]
    print("Test 3b (exact shared-edge adjacency): PASSED")


def test_segmentation_hash_uses_every_pixel_beyond_eighty():
    grid = [[0] * 26 for _ in range(22)]
    for r in range(8):
        for c in range(10):
            grid[1 + r][1 + c] = 1
            grid[12 + r][1 + c] = 1
    grid[9][1] = 1
    grid[20][2] = 1
    objects = [
        node for node in segment_layer(grid)["nodes"]
        if node["color"] == "w"
    ]
    assert [node["pixels"] for node in objects] == [81, 81]
    assert objects[0]["hash"] != objects[1]["hash"]
    print("Test 3c (complete object hash): PASSED")


def test_segmentation_uses_complement_flood_fill_nesting_tree():
    grid = [[0] * 9 for _ in range(9)]
    for r in range(1, 8):
        for c in range(1, 8):
            if r in (1, 7) or c in (1, 7):
                grid[r][c] = 1
    grid[4][4] = 2
    nodes = segment_layer(grid)["nodes"]
    ring = next(node for node in nodes if node["color"] == "w" and node["pixels"] == 24)
    inner_zero = next(node for node in nodes if node["color"] == "W" and node["pixels"] == 24)
    center = next(node for node in nodes if node["color"] == "g")
    assert ring["children"] == [inner_zero["id"]]
    assert inner_zero["children"] == [center["id"]]
    print("Test 3d (complement containment tree): PASSED")


def test_segmentation_exact_default_and_legacy_ablation_switch():
    grid = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    with patch.dict(os.environ, {"ARC_TUFA_EXACT_SEGMENTATION": "true"}):
        exact = segment_layer(grid)
    with patch.dict(os.environ, {"ARC_TUFA_EXACT_SEGMENTATION": "false"}):
        legacy = segment_layer(grid)
    assert len(exact["nodes"]) == 2
    assert len(legacy["nodes"]) == 1
    print("Test 3e (segmentation ablation switch): PASSED")


def test_action_mapping():
    """Test 4: Action name mapping."""
    assert to_model_action("ACTION1") == "UP"
    assert to_model_action("ACTION6") == "MOUSE"
    assert to_engine_action("LEFT") == "ACTION3"
    assert to_engine_action("MOUSE") == "ACTION6"
    assert _format_action_display("ACTION3", {}) == "LEFT"
    assert _format_action_display("ACTION6", {"x": 10, "y": 5}) == "MOUSE(row=5, col=10)"
    assert to_model_action("ACTION7") == "ACTION7"
    assert to_engine_action("ACTION7") == "ACTION7"
    assert normalize_valid_actions([7]) == ["ACTION7"]
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    assert agent._normalize_python_actions(["ACTION7"]) == ["ACTION7"]
    print("Test 4 (Action mapping): PASSED")


def test_llm_config_v3():
    """Test 5: LLMConfig v3 fields."""
    config = LLMConfig()
    assert config.mode == "auto"
    assert config.vllm_base_url == "http://127.0.0.1:1234/v1"
    assert config.vllm_model_name == "vrfai/Qwen3.6-27B-FP8"
    assert config.context_window == 32768
    assert config.max_output_tokens == 4096
    assert config.request_timeout == 120
    print("Test 5 (LLMConfig v3): PASSED")


def test_v17_primary_output_budget_and_prompt_discipline():
    """The final release must use the evidence-backed bounded output budget."""
    assert LLMConfig().max_output_tokens == 4096
    assert codegen_module.MAX_OUTPUT_TOKENS == 4096
    assert codegen_module.LENGTH_CONTINUATION_MAX_TOKENS == 1536
    assert codegen_module.LENGTH_CONTINUATION_TIMEOUT == 35.0
    assert "complete Python tool call immediately" in SYSTEM_PROMPT
    assert "fixed reasoning length" not in SYSTEM_PROMPT
    assert "one to four" in SYSTEM_PROMPT.lower()
    print("Test 5aa (v17 primary output discipline): PASSED")


def test_vllm_result_preserves_finish_reason_usage_and_reasoning():
    """The response boundary must expose explicit truncation evidence."""
    generation_type = getattr(codegen_module, "LLMGenerationResult", None)
    assert generation_type is not None

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({
                "choices": [{
                    "finish_reason": "length",
                    "message": {
                        "content": None,
                        "reasoning_content": "full preserved plan",
                    },
                }],
                "usage": {"prompt_tokens": 123, "completion_tokens": 4096},
            }).encode()

    llm = LLMInterface(LLMConfig(mode="vllm"))
    with patch("urllib.request.urlopen", return_value=FakeResponse()):
        result = llm.generate_vllm(
            [{"role": "user", "content": "act"}],
            tools=[PYTHON_TOOL_DEFINITION],
            max_tokens=4096,
        )

    assert isinstance(result, generation_type)
    assert result.finish_reason == "length"
    assert result.reasoning_content == "full preserved plan"
    assert result.prompt_tokens == 123
    assert result.completion_tokens == 4096
    print("Test 5ab (typed vLLM response): PASSED")


def test_v15_runtime_defaults_and_multimodal_scale():
    """v15 resource defaults must leave hidden-set and notebook-save margin."""
    import base64
    import io
    from PIL import Image

    assert codegen_module.GAME_TIMEOUT == 2700
    assert codegen_module.TOTAL_RUNTIME_SECONDS == 30600
    assert codegen_module.CONCURRENCY == 16

    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._current_valid_actions = ["ACTION3"]
    grid = [[0 for _ in range(64)] for _ in range(64)]
    with patch.dict(
        os.environ,
        {"MULTIMODAL_CONTEXT": "current_grid", "MULTIMODAL_UPSCALE": "4"},
        clear=False,
    ):
        message = agent._build_user_message(grid)

    image_url = message["content"][1]["image_url"]["url"]
    image_bytes = base64.b64decode(image_url.split(",", 1)[1])
    with Image.open(io.BytesIO(image_bytes)) as image:
        assert image.size == (256, 256)
    print("Test 5a (v15 resource defaults): PASSED")


def test_python_tool_definition():
    """Test 6: PYTHON_TOOL_DEFINITION structure."""
    assert PYTHON_TOOL_DEFINITION["type"] == "function"
    assert PYTHON_TOOL_DEFINITION["function"]["name"] == "python"
    assert "code" in PYTHON_TOOL_DEFINITION["function"]["parameters"]["properties"]
    print("Test 6 (PYTHON_TOOL_DEFINITION): PASSED")


def _sandbox_contract_state(with_action=False):
    frames = [
        {
            "action": "init",
            "frame": {
                "grid": [[0]], "ascii": "W", "step": 0,
                "level": 1, "shape": [1, 1],
            },
        },
    ]
    if with_action:
        frames.append({
            "action": "RIGHT",
            "frame": {
                "grid": [[1]], "ascii": "w", "step": 1,
                "level": 1, "shape": [1, 1],
            },
        })
    return {
        "current_frame": frames[-1]["frame"],
        "history": frames,
        "valid_actions": ["RIGHT"],
        "last_action": "RIGHT" if with_action else None,
        "last_action_result": {"executed": True} if with_action else {},
    }


def test_sandbox_predefines_result_and_truthful_initial_action_fields():
    result = codegen_module.run_sandboxed_python(
        "print(result is None, last_action_frame is None, "
        "hasattr(current_frame, 'valid_actions'))",
        initial_state=_sandbox_contract_state(with_action=False),
    )
    assert result.success
    assert result.output.strip() == "True True True"
    print("Test 6aa (truthful initial sandbox globals): PASSED")


def test_runtime_objects_match_documented_attribute_contract():
    result = codegen_module.run_sandboxed_python(
        "print(history[-1].action, last_transition.before_frame.step, "
        "last_transition.after_frame.step, valid_actions)",
        initial_state=_sandbox_contract_state(with_action=True),
    )
    assert result.success
    assert "RIGHT 0 1 ['RIGHT']" in result.output

    parameters = PYTHON_TOOL_DEFINITION["function"]["parameters"]
    assert parameters["additionalProperties"] is False
    description = parameters["properties"]["code"]["description"]
    for name in ("current_frame", "history", "transitions", "valid_actions", "result"):
        assert name in description
    print("Test 6ab (documented runtime object contract): PASSED")


def test_runtime_rejects_misleading_frame_and_history_aliases():
    valid = codegen_module.run_sandboxed_python(
        "print(current_frame.valid_actions)",
        initial_state=_sandbox_contract_state(with_action=True),
    )
    assert valid.success
    assert "RIGHT" in valid.output
    for code, marker in (
        ("print(current_frame.last_action_result)", "AttributeError"),
        ("print(history[-1]['action'])", "TypeError"),
    ):
        result = codegen_module.run_sandboxed_python(
            code,
            initial_state=_sandbox_contract_state(with_action=True),
        )
        assert not result.success
        assert marker in result.error
    print("Test 6ac (no misleading runtime aliases): PASSED")


def test_scientist_note_is_extracted_only_from_leading_comments():
    """Structured memory must come only from the leading Python comment block."""
    code = (
        "# Confirmed rules: LEFT moved the blue object once\n"
        "# Hypotheses: blue object may be controllable\n"
        "# Current goal: reach the yellow target\n"
        "# Plan: test LEFT once\n"
        "print('Plan: this is tool output, not memory')\n"
        "action(['LEFT'])"
    )

    note = codegen_module._extract_scientist_note_from_code(code)

    assert note["confirmed_rules"] == "LEFT moved the blue object once"
    assert note["hypotheses"] == "blue object may be controllable"
    assert note["current_goal"] == "reach the yellow target"
    assert note["current_plan"] == "test LEFT once"
    assert "tool output" not in json.dumps(note)
    print("Test 6a (leading scientist note): PASSED")


def test_partial_world_model_update_preserves_unmentioned_fields():
    """A partial note revises named fields without erasing still-valid knowledge."""
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._summarized_knowledge.update({
        "current_goal": "reach target",
        "confirmed_rules": "LEFT moves the blue object",
    })

    agent._update_summarized_knowledge({"current_plan": "probe RIGHT"})

    assert agent._summarized_knowledge["current_goal"] == "reach target"
    assert agent._summarized_knowledge["confirmed_rules"] == "LEFT moves the blue object"
    assert agent._summarized_knowledge["current_plan"] == "probe RIGHT"
    print("Test 6b (partial world-model update): PASSED")


def test_level_transition_clears_level_memory_but_preserves_cross_level_notes():
    """Tufa clears level-local hypotheses at boundaries and keeps reusable mechanics."""
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._summarized_knowledge.update({
        "confirmed_rules": "SPACE confirms a selection",
        "hypotheses": "current target is yellow",
        "disconfirmed": "LEFT does not select",
        "current_goal": "touch the current target",
        "current_plan": "click the current target",
        "cross_level_notes": "SPACE confirms selections",
    })
    agent._last_step_summary = {"level_transition": True}

    agent._update_summarized_knowledge_from_step_summary()

    assert agent._summarized_knowledge["confirmed_rules"] == "SPACE confirms a selection"
    assert agent._summarized_knowledge["hypotheses"] == ""
    assert agent._summarized_knowledge["disconfirmed"] == ""
    assert agent._summarized_knowledge["current_goal"] == ""
    assert agent._summarized_knowledge["current_plan"] == ""
    assert agent._summarized_knowledge["cross_level_notes"] == "SPACE confirms selections"
    print("Test 6c (world-model boundary reset): PASSED")


def test_game_over_preserves_verified_memory_and_clears_only_goal_and_plan():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._summarized_knowledge.update({
        "confirmed_rules": "RIGHT advances the token",
        "hypotheses": "three advances may unlock the gate",
        "disconfirmed": "SPACE does not open the gate",
        "current_goal": "reach the gate",
        "current_plan": "press RIGHT three times",
        "cross_level_notes": "movement actions are stable",
    })
    agent._last_step_summary = {"game_over": True}

    agent._update_summarized_knowledge_from_step_summary()

    assert agent._summarized_knowledge["confirmed_rules"]
    assert agent._summarized_knowledge["hypotheses"]
    assert agent._summarized_knowledge["disconfirmed"]
    assert agent._summarized_knowledge["cross_level_notes"]
    assert agent._summarized_knowledge["current_goal"] == ""
    assert agent._summarized_knowledge["current_plan"] == ""
    print("Test 6c1 (GAME_OVER memory lifecycle): PASSED")


def test_step_summary_counts_exact_actions_and_boundary_flags():
    """The persisted summary must describe real environment actions, not action() calls."""
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))

    summary = agent._summarize_step_sequence([{
        "executed": True,
        "action_num": 4,
        "level": 2,
        "executed_count": 3,
        "executed_actions": ["LEFT", "RIGHT", "SPACE"],
        "level_completed": True,
        "board_changed": True,
        "stop_reason": "level_completed",
    }])

    assert summary["start_action_num"] == 2
    assert summary["end_action_num"] == 4
    assert summary["executed_count"] == 3
    assert summary["executed_actions"] == ["LEFT", "RIGHT", "SPACE"]
    assert summary["level_transition"] is True
    assert summary["board_changed"] is True
    print("Test 6d (exact step summary): PASSED")


def test_comment_memory_persists_across_analyze_calls_without_game_id_prompt():
    """Required tool calls must persist memory without exposing game identity."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.game_id = "public-looking-id"
    requests = []
    responses = iter([
        _generation_result(tool_calls=[{
                "id": "memory-action",
                "type": "function",
                "name": "python",
                "arguments": {
                    "code": (
                        "# Confirmed rules: blue moves left\n"
                        "# Plan: continue left\n"
                        "action(['LEFT'])"
                    ),
                },
            }]),
        _generation_result(tool_calls=[{
                "id": "second-action",
                "type": "function",
                "name": "python",
                "arguments": {"code": "action(['LEFT'])"},
            }]),
    ])

    def fake_generate(messages, **_kwargs):
        requests.append(json.loads(json.dumps(messages)))
        return next(responses)

    action_num = 0

    def step_env(_arguments):
        nonlocal action_num
        action_num += 1
        return {
            "executed": True,
            "action_num": action_num,
            "level": 1,
            "action_display": "LEFT",
            "executed_count": 1,
            "executed_actions": ["LEFT"],
            "grid": [[0]],
        }

    agent.llm.generate = fake_generate
    first = agent.analyze(
        valid_actions=["ACTION3"],
        current_grid=[[0]],
        step_env=step_env,
    )
    second = agent.analyze(
        valid_actions=["ACTION3"],
        current_grid=[[0]],
        step_env=step_env,
    )

    assert first.step_executed is True
    assert second.step_executed is True
    latest_user = [message for message in requests[-1] if message.get("role") == "user"][-1]
    rendered = json.dumps(latest_user)
    assert "blue moves left" in rendered
    assert "continue left" in rendered
    assert "public-looking-id" not in rendered
    print("Test 6e (required-tool persistent memory): PASSED")


def test_v15_components_can_be_disabled_for_ablation():
    """New memory and metadata components must have clean rollback switches."""
    with patch.dict(
        os.environ,
        {
            "ARC_TUFA_WORLD_MODEL": "false",
            "ARC_ACTION_RESULT_METADATA": "false",
        },
        clear=False,
    ):
        agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
        agent._update_summarized_knowledge({"confirmed_rules": "must not persist"})
        compact = agent._compact_action_result({
            "executed": True,
            "reward": 1.0,
            "state": "WIN",
            "action_name": "ACTION3",
            "action_data": {},
        })
        prompt = json.dumps(agent._build_user_message([[0]]))

    assert agent._summarized_knowledge["confirmed_rules"] == ""
    assert "reward" not in compact
    assert "action_name" not in compact
    assert "SCIENTIST NOTE" not in prompt
    print("Test 6f (v15 feature rollback): PASSED")


def test_typed_world_model_has_an_independent_ablation_switch():
    with patch.dict(
        os.environ,
        {
            "ARC_TUFA_WORLD_MODEL": "true",
            "ARC_TYPED_WORLD_MODEL": "false",
        },
        clear=False,
    ):
        agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
        agent._update_summarized_knowledge({
            "hypotheses": "must not persist",
            "current_plan": "must not render",
        })
        prompt = json.dumps(agent._build_user_message([[0]]))

    assert agent._summarized_knowledge["hypotheses"] == ""
    assert "must not render" not in prompt
    assert "WORKING WORLD MODEL" not in prompt
    print("Test 6g (typed-memory ablation): PASSED")


def test_legacy_world_model_switch_remains_a_hard_rollback():
    requests = []
    with patch.dict(
        os.environ,
        {
            "ARC_TUFA_WORLD_MODEL": "false",
            "ARC_TYPED_WORLD_MODEL": "true",
        },
        clear=False,
    ):
        agent = CodeGenAgent(
            llm_config=LLMConfig(mode="vllm"),
            max_tool_steps=1,
        )
        agent._update_summarized_knowledge({"hypotheses": "must not persist"})
        agent.llm.generate = lambda messages, **_kwargs: (
            requests.append(json.loads(json.dumps(messages)))
            or _generation_result(reasoning="inspection only")
        )
        agent.analyze(valid_actions=["ACTION3"], current_grid=[[0]])

    assert agent._summarized_knowledge["hypotheses"] == ""
    assert requests
    system_prompt = str(requests[0][0].get("content") or "")
    assert "compact revised scientist note" not in system_prompt
    assert "# Confirmed rules:" not in system_prompt
    print("Test 6g1 (legacy memory hard rollback): PASSED")


def test_confirmed_rules_require_a_matching_transition_citation():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._runtime_history = [
        {"action": "init", "grid": [[0]], "level": 1, "step": 0, "result": {}},
        {
            "action": "LEFT",
            "grid": [[1]],
            "level": 1,
            "step": 1,
            "result": {
                "executed": True,
                "board_changed": True,
                "level_completed": False,
                "game_over": False,
                "run_complete": False,
            },
        },
    ]

    agent._update_summarized_knowledge({
        "confirmed_rules": "LEFT always moves the active object",
    })
    assert agent._summarized_knowledge["confirmed_rules"] == ""
    assert "LEFT always moves" in agent._summarized_knowledge["hypotheses"]

    cited = "[LEFT | board_changed=true] LEFT produced a visible board change"
    agent._update_summarized_knowledge({"confirmed_rules": cited})
    assert agent._summarized_knowledge["confirmed_rules"] == cited
    print("Test 6h (transition-cited confirmed rules): PASSED")


def test_confirmed_rules_cannot_overclaim_beyond_cited_observations():
    invalid_claims = [
        "[LEFT | board_changed=true] LEFT changed; RIGHT always wins",
        "[LEFT | executed=true] LEFT always wins every level",
        "[LEFT | game_over=false] LEFT is always safe",
        "[LEFT | board_changed=true] LEFT changed [RIGHT | run_complete=true] RIGHT won",
        "[LEFT | board_changed=true] RIGHT wins immediately",
    ]
    for claim in invalid_claims:
        agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
        agent._runtime_history = [
            {"action": "init", "grid": [[0]], "level": 1, "step": 0, "result": {}},
            {
                "action": "LEFT",
                "grid": [[1]],
                "level": 1,
                "step": 1,
                "result": {
                    "executed": True,
                    "board_changed": True,
                    "game_over": False,
                },
            },
        ]
        agent._update_summarized_knowledge({"confirmed_rules": claim})
        assert agent._summarized_knowledge["confirmed_rules"] == ""
        assert claim in agent._summarized_knowledge["hypotheses"]
    print("Test 6h1 (no citation overclaim): PASSED")


def test_confirmed_rule_constraints_may_use_semicolons_inside_the_citation():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._runtime_history = [
        {"action": "init", "grid": [[0]], "level": 1, "step": 0, "result": {}},
        {
            "action": "LEFT",
            "grid": [[1]],
            "level": 1,
            "step": 1,
            "result": {"executed": True, "board_changed": True},
        },
    ]
    cited = "[LEFT | board_changed=true; step=1] LEFT visibly changed the board"
    agent._update_summarized_knowledge({"confirmed_rules": cited})
    assert agent._summarized_knowledge["confirmed_rules"] == cited
    print("Test 6h2 (citation semicolon parsing): PASSED")


def test_downgraded_rule_is_retained_when_hypothesis_memory_is_full():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._summarized_knowledge["hypotheses"] = "A" * codegen_module.WORLD_MODEL_FIELD_MAX_CHARS
    claim = "UNVERIFIED_NEW_RULE"
    agent._update_summarized_knowledge({"confirmed_rules": claim})
    assert claim in agent._summarized_knowledge["hypotheses"]
    print("Test 6h3 (new downgraded rule retained): PASSED")


def test_explicit_memory_tombstones_clear_stale_beliefs():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._summarized_knowledge.update({
        "confirmed_rules": "stale confirmed rule",
        "hypotheses": "stale hypothesis",
        "current_plan": "stale plan",
    })
    agent._update_summarized_knowledge({
        "confirmed_rules": "clear",
        "hypotheses": "none",
        "current_plan": "n/a",
    })
    assert agent._summarized_knowledge["confirmed_rules"] == ""
    assert agent._summarized_knowledge["hypotheses"] == ""
    assert agent._summarized_knowledge["current_plan"] == ""
    print("Test 6h4 (typed-memory tombstones): PASSED")


def test_detect_mode_transformers():
    """Test 7: detect_mode falls back to transformers."""
    llm = LLMInterface(LLMConfig(mode="transformers"))
    mode = llm.detect_mode()
    assert mode == "transformers"
    print(f"Test 7 (detect_mode transformers): PASSED (mode={mode})")


def test_detect_mode_auto():
    """Test 8: detect_mode auto falls back to transformers (no vLLM server)."""
    llm_auto = LLMInterface(LLMConfig(mode="auto"))
    mode_auto = llm_auto.detect_mode()
    assert mode_auto == "transformers"
    print(f"Test 8 (detect_mode auto): PASSED (mode={mode_auto})")


def test_parse_tool_calls():
    """Test 9: parse_tool_calls still works."""
    text = (
        '<tool_call><function=python>'
        '<parameter=code>action(["LEFT"])</parameter>'
        '</function></tool_call>'
    )
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "python"
    assert "action" in calls[0].parameters["code"]
    print("Test 9 (parse_tool_calls): PASSED")


def test_strict_tool_recovery_rejects_unwrapped_markdown_and_bare_code():
    explicit = (
        '<tool_call><function=python><parameter=code>'
        'action(["LEFT"])</parameter></function></tool_call>'
    )
    invalid = [
        '<function=python><parameter=code>action(["LEFT"])</parameter></function>',
        '```python\naction(["LEFT"])\n```',
        'action(["LEFT"])',
        'I may call action(["LEFT"]) after inspecting.',
        '<tool_call><function=python><parameter=code>action(["LEFT"])',
    ]
    with patch.dict(os.environ, {"ARC_STRICT_TOOL_RECOVERY": "true"}):
        assert len(parse_tool_calls(explicit)) == 1
        assert len(codegen_module.recover_tool_calls_from_markup(explicit)) == 1
        for text in invalid:
            assert parse_tool_calls(text) == []
            assert codegen_module.recover_tool_calls_from_markup(text) == []
    print("Test 9a (strict tool recovery): PASSED")


def test_parse_tool_calls_inside_think_tags():
    """Tufa-compatible recovery must preserve markup inside think tags."""
    text = (
        '<think>planning\n<tool_call><function=python>'
        '<parameter=code>action(["LEFT"])</parameter>'
        '</function></tool_call></think>'
    )
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "python"
    assert calls[0].parameters["code"] == 'action(["LEFT"])'
    print("Test 10 (tool markup in think tags): PASSED")


def test_reasoning_markup_recovery_executes_tool():
    """Reasoning-only markup must be recovered before thinking-only control flow."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.game_id = "markup"
    agent.llm.generate = lambda *_args, **_kwargs: _generation_result(
        reasoning=(
            '<tool_call><function=python><parameter=code>'
            'action(["LEFT"])</parameter></function></tool_call>'
        ),
    )
    executed = []

    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda arguments: executed.append(arguments) or {
            "executed": True,
            "action_display": "ACTION3",
            "grid": [[0]],
        },
        current_grid=[[0]],
    )

    assert result.step_executed is True
    assert executed == [{"actions": [{"action": "ACTION3"}]}]
    assert agent.get_stats()["total_actions"] == 1
    print("Test 11 (reasoning markup recovery): PASSED")


def test_content_markup_is_not_duplicated_in_persisted_assistant_text():
    markup = (
        '<tool_call><function=python><parameter=code>'
        'action(["LEFT"])</parameter></function></tool_call>'
    )
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.llm.generate = lambda *_args, **_kwargs: _generation_result(
        content=markup,
        finish_reason="tool_calls",
    )

    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda _arguments: {
            "executed": True,
            "executed_count": 1,
            "requested_count": 1,
            "action_display": "LEFT",
            "valid_actions": ["ACTION3"],
            "grid": [[0]],
        },
        current_grid=[[0]],
    )

    assert result.step_executed
    assistant_messages = [
        message for message in agent._history_messages
        if message.get("role") == "assistant"
    ]
    assert assistant_messages
    assert all(
        "<tool_call>" not in str(message.get("content") or "")
        for message in assistant_messages
    )
    assert assistant_messages[-1].get("tool_calls")
    print("Test 11a (content markup stripped from history): PASSED")


def test_reasoning_discussion_is_not_executed_as_bare_code():
    """Only explicit markup may recover a tool from reasoning text."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.llm.generate = lambda *_args, **_kwargs: _generation_result(
        reasoning="I should call action(['LEFT']) after I understand the board.",
    )

    result = agent.analyze(valid_actions=["ACTION3"], current_grid=[[0]])

    assert result.step_executed is False
    assert agent._total_sandbox_calls == 0
    print("Test 12 (reasoning discussion is not code): PASSED")


def test_empty_tool_arguments_return_native_tool_error():
    """Invalid structured calls must still close the assistant/tool protocol pair."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=2,
    )
    requests = []
    responses = iter([
        _generation_result(tool_calls=[
            {"id": "empty-1", "type": "function", "name": "python", "arguments": {"code": ""}},
        ]),
        _generation_result(tool_calls=[
            {"id": "act-1", "type": "function", "name": "python", "arguments": {"code": "action(['LEFT'])"}},
        ]),
    ])

    def fake_generate(messages, **_kwargs):
        requests.append(json.loads(json.dumps(messages)))
        return next(responses)

    agent.llm.generate = fake_generate
    result = agent.analyze(
        valid_actions=["ACTION3"],
        current_grid=[[0]],
        step_env=lambda _arguments: {"executed": True, "grid": [[0]]},
    )

    assert result.step_executed is True
    error_message = next(m for m in requests[1] if m.get("role") == "tool")
    assert error_message["tool_call_id"] == "empty-1"
    print("Test 13 (native empty-argument error): PASSED")


def test_host_syntax_validation_returns_native_tool_error_before_sandbox():
    """Malformed Python should be repaired without spawning a sandbox process."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=2,
    )
    requests = []
    responses = iter([
        _generation_result(tool_calls=[{
                "id": "bad-code",
                "type": "function",
                "name": "python",
                "arguments": {"code": "for value in:\n    print(value)"},
            }]),
        _generation_result(tool_calls=[{
                "id": "fixed-code",
                "type": "function",
                "name": "python",
                "arguments": {"code": "action(['LEFT'])"},
            }]),
    ])

    def fake_generate(messages, **_kwargs):
        requests.append(json.loads(json.dumps(messages)))
        return next(responses)

    executed = []
    agent.llm.generate = fake_generate
    result = agent.analyze(
        valid_actions=["ACTION3"],
        current_grid=[[0]],
        step_env=lambda arguments: executed.append(arguments) or {
            "executed": True,
            "action_num": 1,
            "level": 1,
            "action_display": "LEFT",
            "grid": [[0]],
        },
    )

    assert result.step_executed is True
    assert agent._total_sandbox_calls == 1
    second_request_tool_result = next(
        message for message in requests[1]
        if message.get("role") == "tool" and message.get("tool_call_id") == "bad-code"
    )
    assert "Python syntax error" in second_request_tool_result["content"]
    assert len(executed) == 1
    print("Test 13a (host syntax validation): PASSED")


def test_vllm_required_payload_and_timeout():
    """Every game turn is bounded and requires the only available tool."""
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call-python-1",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": '{"code":"action([\\"LEFT\\"])"}',
                            }
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode()

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data.decode())
        captured["timeout"] = timeout
        return FakeResponse()

    config = LLMConfig(mode="vllm", max_output_tokens=8192, request_timeout=120)
    llm = LLMInterface(config)
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        result = llm.generate_vllm(
            [{"role": "user", "content": "act"}],
            tools=[PYTHON_TOOL_DEFINITION],
            max_tokens=config.max_output_tokens,
        )

    assert captured["payload"]["tool_choice"] == "required"
    assert captured["payload"]["max_tokens"] == 8192
    assert "seed" not in captured["payload"]
    assert captured["timeout"] == 120
    assert result.tool_calls[0]["id"] == "call-python-1"
    assert result.tool_calls[0]["arguments"]["code"] == 'action(["LEFT"])'
    print("Test 11 (required payload and timeout): PASSED")


def test_vllm_optional_seed_is_strict_and_absent_by_default():
    captured = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {},
            }).encode()

    def fake_urlopen(request, timeout):
        captured.append(json.loads(request.data.decode()))
        return FakeResponse()

    llm = LLMInterface(LLMConfig(mode="vllm"))
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        with patch.dict(os.environ, {"ARC_LLM_SEED": "20260717"}, clear=False):
            llm.generate_vllm([{"role": "user", "content": "act"}])
        with patch.dict(os.environ, {"ARC_LLM_SEED": "invalid"}, clear=False):
            try:
                llm.generate_vllm([{"role": "user", "content": "act"}])
            except RuntimeError as exc:
                assert "integer" in str(exc)
            else:
                raise AssertionError("invalid ARC_LLM_SEED must fail closed")

    assert captured[0]["seed"] == 20260717
    assert len(captured) == 1
    print("Test 11a (strict optional vLLM seed): PASSED")


def test_vllm_latency_is_sampled_without_changing_response():
    """Telemetry must measure the request while preserving its response."""
    llm = LLMInterface(LLMConfig(mode="vllm"))
    llm._active_mode = "vllm"
    llm.generate_vllm = lambda *_args, **_kwargs: _generation_result(
        tool_calls=[{"name": "python", "arguments": {"code": "action(['LEFT'])"}}],
        reasoning="reasoning",
    )

    with patch("code_gen_agent.time.monotonic", side_effect=[10.0, 12.5]):
        response = llm.generate([{"role": "user", "content": "act"}])

    assert response.reasoning_content == "reasoning"
    assert llm.get_latency_samples() == [2.5]
    print("Test 11b (vLLM latency sample): PASSED")


def test_vllm_transport_timeout_raises_typed_failure():
    """LLMInterface must expose timeouts as typed failures, never empty responses."""
    llm = LLMInterface(LLMConfig(mode="vllm"))
    llm._active_mode = "vllm"
    llm.generate_vllm = lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError("timed out"))

    try:
        llm.generate([{"role": "user", "content": "act"}])
    except codegen_module.LLMGenerationError as exc:
        assert exc.retryable is True
        assert "timed out" in str(exc)
    else:
        raise AssertionError("Expected LLMGenerationError")
    print("Test 11c (typed vLLM timeout): PASSED")


def test_vllm_context_overflow_forces_complete_history_reduction_and_retries():
    """A server-side context rejection must not repeat the identical request forever."""
    llm = LLMInterface(LLMConfig(mode="vllm"))
    llm._active_mode = "vllm"
    requests = []

    def fake_generate(messages, **_kwargs):
        requests.append(json.loads(json.dumps(messages)))
        if len(requests) == 1:
            raise RuntimeError("vLLM HTTP 400: maximum context length exceeded")
        return _generation_result(
            tool_calls=[{"name": "python", "arguments": {"code": "action(['LEFT'])"}}],
        )

    llm.generate_vllm = fake_generate
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old-state"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "old-call",
                "type": "function",
                "function": {"name": "python", "arguments": '{"code":"print(1)"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "old-call", "content": "old-result"},
        {"role": "user", "content": "current-state"},
    ]

    response = llm.generate(messages)

    assert response.tool_calls
    assert len(requests) == 2
    assert len(requests[1]) < len(requests[0])
    assert messages == requests[1]
    assert requests[1][0]["role"] == "system"
    assert requests[1][-1]["content"] == "current-state"
    for index, message in enumerate(requests[1]):
        if message.get("role") == "tool":
            assert index > 0 and requests[1][index - 1].get("role") == "assistant"
    print("Test 11d (context-overflow recovery): PASSED")


def _v16_generation_result(**kwargs):
    generation_type = getattr(codegen_module, "LLMGenerationResult", None)
    assert generation_type is not None
    return generation_type(**kwargs)


def _confirmed_right_step(arguments):
    assert arguments["actions"] == [{"action": "ACTION4"}]
    return {
        "executed": True,
        "executed_count": 1,
        "requested_count": 1,
        "action_num": 1,
        "level": 1,
        "score": 0,
        "reward": 0,
        "state": "NOT_FINISHED",
        "valid_actions": ["ACTION4"],
        "board_changed": False,
        "done": False,
        "level_completed": False,
        "game_over": False,
        "run_complete": False,
        "action_name": "ACTION4",
        "action_display": "RIGHT",
        "grid": [[0]],
        "history": [
            {"action": "init", "grid": [[0]], "level": 1, "step": 0},
            {"action": "RIGHT", "grid": [[0]], "level": 1, "step": 1},
        ],
    }


def test_length_stop_invokes_one_non_thinking_tool_continuation():
    """Only an explicit length stop gets one bounded no-thinking completion."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    responses = iter([
        _v16_generation_result(
            reasoning_content="inspect objects then act",
            finish_reason="length",
            completion_tokens=4096,
        ),
        _v16_generation_result(
            tool_calls=[{
                "id": "continued-python",
                "type": "function",
                "name": "python",
                "arguments": {"code": "action(['RIGHT'])"},
            }],
            finish_reason="tool_calls",
            completion_tokens=40,
        ),
    ])
    calls = []

    def fake_generate(messages, **kwargs):
        calls.append({
            "messages": json.loads(json.dumps(messages)),
            **kwargs,
        })
        return next(responses)

    agent.llm.generate = fake_generate
    result = agent.analyze(
        valid_actions=["ACTION4"],
        step_env=_confirmed_right_step,
        current_grid=[[0]],
    )

    assert result.step_executed
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 4096
    assert calls[0].get("enable_thinking", True) is True
    assert calls[1]["max_tokens"] == 1536
    assert calls[1]["enable_thinking"] is False
    assert calls[1]["request_timeout"] <= 35
    continuation_messages = calls[1]["messages"]
    assert continuation_messages[-2]["reasoning"] == "inspect objects then act"
    assert "reasoning_content" not in continuation_messages[-2]
    assert continuation_messages[-1]["role"] == "user"
    assert len(calls) == 2
    print("Test 11e (bounded length continuation): PASSED")


def test_normal_tool_call_never_invokes_length_continuation():
    """A normal structured response must stay on the one-request fast path."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    calls = []

    def fake_generate(messages, **kwargs):
        calls.append(kwargs)
        return _v16_generation_result(
            tool_calls=[{
                "id": "normal-python",
                "type": "function",
                "name": "python",
                "arguments": {"code": "action(['RIGHT'])"},
            }],
            finish_reason="tool_calls",
        )

    agent.llm.generate = fake_generate
    result = agent.analyze(
        valid_actions=["ACTION4"],
        step_env=_confirmed_right_step,
        current_grid=[[0]],
    )

    assert result.step_executed
    assert len(calls) == 1
    print("Test 11f (normal response no continuation): PASSED")


def test_empty_reasoning_length_stop_continues_from_original_context():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    responses = iter([
        _generation_result(finish_reason="length", completion_tokens=4096),
        _generation_result(
            tool_calls=[{
                "id": "empty-reasoning-continuation",
                "type": "function",
                "name": "python",
                "arguments": {"code": "action(['RIGHT'])"},
            }],
            finish_reason="tool_calls",
        ),
    ])
    calls = []

    def fake_generate(messages, **kwargs):
        calls.append({"messages": json.loads(json.dumps(messages)), **kwargs})
        return next(responses)

    agent.llm.generate = fake_generate
    result = agent.analyze(
        current_grid=[[0]],
        valid_actions=["ACTION4"],
        step_env=_confirmed_right_step,
    )
    assert result.step_executed
    assert len(calls) == 2
    assert calls[1]["messages"][-1]["role"] == "user"
    assert not any(
        message.get("role") == "assistant" and "reasoning" in message
        for message in calls[1]["messages"]
    )
    print("Test 11g (empty-reasoning continuation): PASSED")


def test_length_continuation_keeps_primary_content_when_reasoning_is_empty():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    responses = iter([
        _generation_result(
            content="partial analysis that must survive",
            finish_reason="length",
            completion_tokens=4096,
        ),
        _generation_result(
            tool_calls=[{
                "id": "content-continuation",
                "type": "function",
                "name": "python",
                "arguments": {"code": "action(['RIGHT'])"},
            }],
            finish_reason="tool_calls",
        ),
    ])
    calls = []

    def fake_generate(messages, **kwargs):
        calls.append({"messages": json.loads(json.dumps(messages)), **kwargs})
        return next(responses)

    agent.llm.generate = fake_generate
    result = agent.analyze(
        current_grid=[[0]],
        valid_actions=["ACTION4"],
        step_env=_confirmed_right_step,
    )

    assert result.step_executed
    assert calls[1]["messages"][-2]["content"] == "partial analysis that must survive"
    print("Test 11g1 (continuation keeps primary content): PASSED")


def test_failed_length_continuation_is_finite_and_preserves_bounded_checkpoint():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=4,
    )
    previous = [{"role": "user", "content": "known-good"}]
    agent._history_messages = json.loads(json.dumps(previous))
    responses = iter([
        _generation_result(
            reasoning="unfinished",
            finish_reason="length",
            completion_tokens=4096,
        ),
        _generation_result(finish_reason="length", completion_tokens=1536),
    ])
    calls = []

    def fake_generate(messages, **kwargs):
        calls.append({"messages": json.loads(json.dumps(messages)), **kwargs})
        return next(responses)

    agent.llm.generate = fake_generate
    result = agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"])
    assert result.retryable_failure
    assert len(calls) == 2
    assert agent._history_messages != previous
    rendered = json.dumps(agent._history_messages)
    assert "unfinished" in rendered
    assert len(rendered) <= 12000
    assert all(
        "Continue from the existing analysis" not in json.dumps(message)
        for message in agent._history_messages
    )
    print("Test 11h (finite continuation checkpoint): PASSED")


def test_length_continuation_transport_failure_preserves_primary_checkpoint():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=4,
    )
    previous = [{"role": "user", "content": "known-good"}]
    agent._history_messages = json.loads(json.dumps(previous))
    calls = []

    def fake_generate(messages, **kwargs):
        calls.append({"messages": json.loads(json.dumps(messages)), **kwargs})
        if len(calls) == 1:
            return _generation_result(
                reasoning="primary reasoning checkpoint",
                finish_reason="length",
                completion_tokens=4096,
            )
        raise codegen_module.LLMGenerationError("timed out", retryable=True)

    agent.llm.generate = fake_generate
    result = agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"])

    assert result.retryable_failure
    assert len(calls) == 2
    assert agent._history_messages != previous
    rendered = json.dumps(agent._history_messages)
    assert "primary reasoning checkpoint" in rendered
    assert "Continue from the existing analysis" not in rendered
    print("Test 11i (continuation exception checkpoint): PASSED")


def test_native_tool_history_is_preserved_between_tool_calls():
    """Qwen must receive the native assistant/tool protocol on follow-up calls."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=2,
    )
    agent.game_id = "protocol"
    requests = []
    responses = iter([
        _generation_result(
            tool_calls=[{
                "id": "call-inspect",
                "type": "function",
                "name": "python",
                "arguments": {"code": "print(len(current_frame.segmentation['nodes']))"},
            }],
            reasoning="inspect hypothesis",
        ),
        _generation_result(tool_calls=[{
                "id": "call-act",
                "type": "function",
                "name": "python",
                "arguments": {"code": "action(['LEFT'])"},
            }]),
    ])

    def fake_generate(messages, **_kwargs):
        requests.append(json.loads(json.dumps(messages)))
        return next(responses)

    agent.llm.generate = fake_generate
    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda _arguments: {
            "executed": True,
            "action_display": "ACTION3",
            "grid": [[0]],
        },
        current_grid=[[0]],
    )

    assert result.step_executed is True
    second_request = requests[1]
    assistant = next(m for m in second_request if m.get("role") == "assistant")
    assert assistant["tool_calls"][0]["id"] == "call-inspect"
    assert assistant["reasoning"] == "inspect hypothesis"
    assert "reasoning_content" not in assistant
    tool_result = next(m for m in second_request if m.get("role") == "tool")
    assert tool_result["tool_call_id"] == "call-inspect"
    print("Test 12 (native tool history): PASSED")


def test_thinking_only_followup_preserves_full_reasoning_with_request_key():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=2,
    )
    full_reasoning = "world-model-" + ("evidence" * 200)
    requests = []
    responses = iter([
        _generation_result(reasoning=full_reasoning, finish_reason="stop"),
        _generation_result(
            tool_calls=[{
                "id": "thinking-followup-act",
                "type": "function",
                "name": "python",
                "arguments": {"code": "action(['LEFT'])"},
            }],
            finish_reason="tool_calls",
        ),
    ])

    def fake_generate(messages, **_kwargs):
        requests.append(json.loads(json.dumps(messages)))
        return next(responses)

    agent.llm.generate = fake_generate
    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda _arguments: {
            "executed": True,
            "action_display": "LEFT",
            "grid": [[0]],
        },
        current_grid=[[0]],
    )

    assert result.step_executed is True
    assistant = next(
        message
        for message in requests[1]
        if message.get("role") == "assistant" and "reasoning" in message
    )
    assert assistant["reasoning"] == full_reasoning
    assert assistant["content"] is None
    assert "reasoning_content" not in assistant
    print("Test 12a (thinking-only reasoning continuation): PASSED")


def test_request_history_is_trimmed_by_budget_without_breaking_tool_pairs():
    """Reasoning history must fit the model context and retain complete turns."""
    messages = [{"role": "system", "content": "system"}]
    for idx in range(8):
        messages.extend([
            {"role": "user", "content": "state-" + str(idx) + ("x" * 1000)},
            {
                "role": "assistant",
                "reasoning": "hypothesis-" + str(idx) + ("y" * 3000),
                "content": None,
                "tool_calls": [{
                    "id": f"call-{idx}",
                    "type": "function",
                    "function": {"name": "python", "arguments": '{"code":"print(1)"}'},
                }],
            },
            {"role": "tool", "tool_call_id": f"call-{idx}", "content": "result"},
        ])
    messages.append({"role": "user", "content": "current-state"})

    trimmed = _trim_request_messages(messages, token_budget=3500)

    assert trimmed[0]["role"] == "system"
    assert trimmed[-1]["content"] == "current-state"
    assert len(trimmed) < len(messages)
    expected = []
    observed = []
    for message in trimmed:
        if message.get("role") == "assistant":
            expected.extend(tc["id"] for tc in message.get("tool_calls", []))
        elif message.get("role") == "tool":
            observed.append(message["tool_call_id"])
    assert observed == expected
    print("Test 13 (token-budgeted native history): PASSED")


def test_single_user_turn_trims_oldest_complete_tool_exchanges():
    """One long current turn must still fit without orphaning tool messages."""
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "current-state"},
    ]
    for index in range(6):
        call_id = f"call-{index}"
        messages.extend([
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "python", "arguments": '{"code":"result=1"}'},
                }],
            },
            {"role": "tool", "tool_call_id": call_id, "content": "x" * 3000},
        ])

    trimmed = _trim_request_messages(messages, token_budget=2500)

    assert _estimate_tokens(trimmed) <= 2500
    assert trimmed[0]["role"] == "system"
    assert trimmed[1]["role"] == "user"
    assert trimmed[1]["content"] == "current-state"
    assert len(trimmed) < len(messages)
    known_calls = set()
    for message in trimmed:
        if message.get("role") == "assistant":
            known_calls.update(call["id"] for call in message.get("tool_calls", []))
        if message.get("role") == "tool":
            assert message["tool_call_id"] in known_calls
    print("Test 13b (single-turn context trimming): PASSED")


def test_request_budget_includes_tool_schema_and_choice():
    """The active-context estimate must include the required Python tool contract."""
    tools = [{
        "type": "function",
        "function": {
            "name": "python",
            "description": "z" * 2400,
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }]
    messages = [{"role": "system", "content": "system"}]
    for index in range(6):
        messages.extend([
            {"role": "user", "content": f"state-{index}-" + ("x" * 900)},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"call-{index}",
                    "type": "function",
                    "function": {"name": "python", "arguments": '{"code":"print(1)"}'},
                }],
            },
            {"role": "tool", "tool_call_id": f"call-{index}", "content": "result"},
        ])

    trimmed = _trim_request_messages(messages, token_budget=1800, tools=tools)

    assert codegen_module._estimate_request_tokens(trimmed, tools=tools) <= 1800
    assert len(trimmed) < len(messages)
    assert trimmed[0]["role"] == "system"
    assert trimmed[1]["role"] == "user"
    print("Test 13c (tool-aware context budget): PASSED")


def test_persistent_history_is_bounded_by_assistant_turns():
    """Tufa history persistence keeps recent complete turns, not a raw message count."""
    messages = []
    for index in range(35):
        messages.extend([
            {"role": "user", "content": f"state-{index}"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"call-{index}",
                    "type": "function",
                    "function": {"name": "python", "arguments": '{"code":"print(1)"}'},
                }],
            },
            {"role": "tool", "tool_call_id": f"call-{index}", "content": "1"},
        ])

    history = codegen_module._persistent_history_messages(messages, max_assistant_turns=30)

    assert history[0]["role"] == "user"
    assert sum(message.get("role") == "assistant" for message in history) == 30
    expected_ids = [
        call["id"]
        for message in history if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
    ]
    observed_ids = [
        message["tool_call_id"] for message in history if message.get("role") == "tool"
    ]
    assert observed_ids == expected_ids
    print("Test 13d (assistant-turn history bound): PASSED")


def test_persisted_native_history_starts_with_user_and_has_complete_tool_pairs():
    """Long histories and multi-call responses must remain valid OpenAI chat input."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.game_id = "history"
    agent._history_messages = []
    for idx in range(12):
        agent._history_messages.extend([
            {"role": "user", "content": f"state-{idx}"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"old-{idx}",
                    "type": "function",
                    "function": {"name": "python", "arguments": '{"code":"print(1)"}'},
                }],
            },
            {"role": "tool", "tool_call_id": f"old-{idx}", "content": "1"},
        ])
    agent.llm.generate = lambda *_args, **_kwargs: _generation_result(
        tool_calls=[
            {
                "id": "act-first",
                "type": "function",
                "name": "python",
                "arguments": {"code": "action(['LEFT'])"},
            },
            {
                "id": "skipped-second",
                "type": "function",
                "name": "python",
                "arguments": {"code": "print('stale')"},
            },
        ],
    )

    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda _arguments: {
            "executed": True,
            "action_display": "ACTION3",
            "grid": [[0]],
        },
        current_grid=[[0]],
    )

    assert result.step_executed is True
    assert agent._history_messages[0]["role"] == "user"
    expected_tool_ids = []
    observed_tool_ids = []
    for message in agent._history_messages:
        if message.get("role") == "assistant":
            expected_tool_ids.extend(tc["id"] for tc in message.get("tool_calls", []))
        elif message.get("role") == "tool":
            observed_tool_ids.append(message["tool_call_id"])
    assert observed_tool_ids == expected_tool_ids
    assert "skipped-second" in observed_tool_ids
    print("Test 13 (valid persisted native history): PASSED")


def test_distinct_inspections_are_not_treated_as_stalls():
    """Useful inspection may precede action; only repeated no-progress output should stop."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=5,
    )
    agent.game_id = "inspection"
    responses = []
    for idx in range(4):
        responses.append(_generation_result(tool_calls=[{
                "id": f"inspect-{idx}",
                "type": "function",
                "name": "python",
                "arguments": {"code": f"print({idx})"},
            }]))
    responses.append(_generation_result(tool_calls=[{
            "id": "act-1",
            "type": "function",
            "name": "python",
            "arguments": {"code": "action(['LEFT'])"},
        }]))
    response_iter = iter(responses)
    agent.llm.generate = lambda *_args, **_kwargs: next(response_iter)

    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda _arguments: {
            "executed": True,
            "action_display": "ACTION3",
            "grid": [[0]],
        },
        current_grid=[[0]],
    )

    assert result.step_executed is True
    print("Test 13 (distinct inspections): PASSED")


def _repeating_python_generation(code, calls):
    calls.append(len(calls) + 1)
    return _generation_result(tool_calls=[{
        "id": f"repeat-{len(calls)}",
        "type": "function",
        "name": "python",
        "arguments": {"code": code},
    }])


def test_identical_failed_code_is_blocked_across_analyze_calls():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    calls = []
    agent.llm.generate = lambda *_args, **_kwargs: _repeating_python_generation(
        "raise ValueError('same')", calls,
    )
    first = agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"])
    sandbox_count = agent._total_sandbox_calls
    second = agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"])
    rendered_history = json.dumps(agent._history_messages)
    assert first.retryable_failure and second.retryable_failure
    assert agent._total_sandbox_calls == sandbox_count
    assert "already ran in the identical state" in rendered_history
    print("Test 13e (cross-analyze failed-code evidence): PASSED")


def test_state_change_allows_same_failed_code_again():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    calls = []
    agent.llm.generate = lambda *_args, **_kwargs: _repeating_python_generation(
        "print('inspect')", calls,
    )
    agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"])
    before = agent._total_sandbox_calls
    agent.analyze(current_grid=[[1]], valid_actions=["ACTION4"])
    assert agent._total_sandbox_calls == before + 1
    print("Test 13f (state change releases code evidence): PASSED")


def test_action_number_change_releases_failed_code_in_same_visible_state():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    calls = []
    agent.llm.generate = lambda *_args, **_kwargs: _repeating_python_generation(
        "print(last_action_result)", calls,
    )
    agent._last_action_result = {"action_display": "LEFT", "executed": True}
    agent.analyze(action_num=1, current_grid=[[0]], valid_actions=["ACTION4"])
    before = agent._total_sandbox_calls
    agent._last_action_result = {"action_display": "RIGHT", "executed": True}
    agent.analyze(action_num=2, current_grid=[[0]], valid_actions=["ACTION4"])
    assert agent._total_sandbox_calls == before + 1
    print("Test 13f1 (real-action progress releases code evidence): PASSED")


def test_confirmed_action_code_is_never_blacklisted_for_unchanged_grid():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    calls = []
    agent.llm.generate = lambda *_args, **_kwargs: _repeating_python_generation(
        "action(['RIGHT'])", calls,
    )

    def confirmed(_arguments):
        return {
            "executed": True,
            "executed_count": 1,
            "action_num": 1,
            "valid_actions": ["ACTION4"],
            "grid": [[0]],
        }

    agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"], step_env=confirmed)
    before = agent._total_sandbox_calls
    agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"], step_env=confirmed)
    assert agent._total_sandbox_calls == before + 1
    assert len(agent._failed_code_evidence) == 0
    print("Test 13g (confirmed action never blacklisted): PASSED")


def test_memory_telemetry_logs_shape_not_content():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    secret = "SECRET-WORLD-MODEL-CONTENT"
    with patch.object(codegen_module.logger, "info") as info:
        agent._update_summarized_knowledge({"confirmed_rules": secret})
        agent.reset_game("telemetry-reset")
    rendered = "\n".join(str(call.args) for call in info.call_args_list)
    assert secret not in rendered
    assert "confirmed_rules" in rendered
    assert str(len(secret)) in rendered
    assert "memory_hash" in rendered
    assert "new_game" in rendered
    print("Test 13h (content-free memory telemetry): PASSED")


def test_analyzer_checks_stop_between_llm_requests():
    """A request completing at the hard deadline must not start another request."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=12,
    )
    calls = 0
    stop = False

    def fake_generate(*_args, **_kwargs):
        nonlocal calls, stop
        calls += 1
        stop = True
        return _generation_result()

    agent.llm.generate = fake_generate
    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda _arguments: {"executed": True},
        current_grid=[[0]],
        should_stop=lambda: stop,
    )

    assert calls == 1
    assert result.retryable_failure is True
    print("Test 14 (analyzer stop callback): PASSED")


def test_llm_timeout_aborts_turn_without_polluting_history():
    """A transport timeout must not become an empty model response and retry loop."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=12,
    )
    previous_history = [{"role": "user", "content": "known-good-history"}]
    agent._history_messages = json.loads(json.dumps(previous_history))
    calls = 0

    def fail_generation(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise codegen_module.LLMGenerationError("timed out", retryable=True)

    agent.llm.generate = fail_generation
    result = agent.analyze(valid_actions=["ACTION3"], current_grid=[[0]])

    assert calls == 1
    assert result.step_executed is False
    assert result.retryable_failure is True
    assert agent._history_messages == previous_history
    print("Test 14a (LLM timeout abort): PASSED")


def test_runtime_budget_starts_at_notebook_start_and_scales_game_cap():
    """Setup time must count, while per-game time uses the available parallel budget."""
    assert _runtime_deadline(1000.0, 31200.0, now=2000.0) == 32200.0
    timeout = _effective_game_timeout(
        configured_timeout=3600,
        total_runtime=31200,
        n_games=135,
        concurrency=16,
    )
    assert 3000 <= timeout <= 3600
    print("Test 14 (runtime budget): PASSED")


def test_submission_finalization_deadline_extends_beyond_gameplay_cutoff():
    deadline = codegen_module._submission_finalization_deadline(
        1000.0,
        grace_seconds=900.0,
    )
    assert deadline == 1900.0
    assert codegen_module._submission_finalization_deadline(
        1000.0,
        grace_seconds=99999.0,
    ) == 2800.0
    print("Test 14b (submission finalization grace): PASSED")


def test_competition_rerun_uses_best_sdk_mode():
    """Competition mode must never silently degrade to ONLINE."""
    from arc_agi import OperationMode

    assert _competition_operation_mode(OperationMode) is OperationMode.COMPETITION

    class ProductionMode:
        ONLINE = "online"
        COMPETITION = "competition"

    assert _competition_operation_mode(ProductionMode) == "competition"

    class LegacyMode:
        ONLINE = "online"

    try:
        _competition_operation_mode(LegacyMode)
    except RuntimeError as exc:
        assert "COMPETITION" in str(exc)
    else:
        raise AssertionError("Legacy ONLINE fallback was accepted")
    print("Test 15 (competition SDK mode): PASSED")


def test_rerun_truthy_values_and_false_values():
    for value in ("true", "TRUE", "1", "yes", "on"):
        with patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": value}):
            assert codegen_module._competition_rerun_requested()
    for value in ("", "0", "false", "no", "off"):
        with patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": value}):
            assert not codegen_module._competition_rerun_requested()
    print("Test 15c (strict rerun truthy parser): PASSED")


def test_unknown_nonempty_rerun_value_fails_closed():
    with patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": "maybe"}):
        try:
            codegen_module._competition_rerun_requested()
        except RuntimeError as exc:
            assert "unrecognized" in str(exc).lower()
        else:
            raise AssertionError("Unknown rerun value was accepted")
    print("Test 15d (unknown rerun value rejected): PASSED")


def _write_submission(path, rows):
    import pandas as pd
    pd.DataFrame(
        rows,
        columns=["row_id", "game_id", "end_of_game", "score"],
    ).to_parquet(path, index=False)


def test_actual_placeholder_signature_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.parquet"
        _write_submission(path, [["1_0", "1", True, 1]])
        try:
            codegen_module._validate_submission_file(path)
        except RuntimeError as exc:
            assert "placeholder" in str(exc).lower()
        else:
            raise AssertionError("Known placeholder submission was accepted")
    print("Test 15e (actual placeholder rejected): PASSED")


def test_changed_valid_submission_is_waited_for_and_validated():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.parquet"
        _write_submission(path, [["old_0", "old", True, 0]])
        old_signature = codegen_module._submission_file_signature(path)
        _write_submission(path, [
            ["game-a_0", "game-a", False, 0.25],
            ["game-a_1", "game-a", True, 0.5],
        ])
        observed = codegen_module._wait_for_submission_file(
            path,
            previous_signature=old_signature,
            hard_deadline=10_000.0,
            timeout_s=60,
            poll_interval=0,
            now_fn=lambda: 1.0,
            sleep_fn=lambda _seconds: None,
        )
        frame = codegen_module._validate_submission_file(
            path,
            previous_signature=old_signature,
        )
        assert observed != old_signature
        assert len(frame) == 2
    print("Test 15f (changed valid submission): PASSED")


def test_submission_wait_ignores_partial_parquet_until_valid():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.parquet"
        _write_submission(path, [["old_0", "old", True, 0]])
        old_signature = codegen_module._submission_file_signature(path)
        path.write_bytes(b"partial")
        clock = [1.0]
        repaired = [False]

        def now():
            return clock[0]

        def sleep(seconds):
            clock[0] += max(0.05, float(seconds))
            if not repaired[0]:
                repaired[0] = True
                _write_submission(path, [
                    ["game-a_0", "game-a", False, 0.25],
                    ["game-a_1", "game-a", True, 0.5],
                ])

        observed = codegen_module._wait_for_submission_file(
            path,
            previous_signature=old_signature,
            hard_deadline=10.0,
            timeout_s=9.0,
            poll_interval=0.05,
            now_fn=now,
            sleep_fn=sleep,
        )
        frame = codegen_module._validate_submission_file(
            path,
            previous_signature=old_signature,
        )

        assert repaired[0]
        assert observed == codegen_module._submission_file_signature(path)
        assert len(frame) == 2
    print("Test 15f1 (partial parquet wait): PASSED")


def test_submission_schema_rejects_null_nonboolean_and_nonfinite_values():
    invalid_rows = [
        [[None, "game-a", True, 0.5]],
        [["game-a_0", None, True, 0.5]],
        [["game-a_0", "game-a", "not-a-bool", 0.5]],
        [["game-a_0", "game-a", True, float("nan")]],
    ]
    for rows in invalid_rows:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.parquet"
            _write_submission(path, rows)
            try:
                codegen_module._validate_submission_file(path)
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"Invalid submission row was accepted: {rows!r}")
    print("Test 15f2 (strict submission schema): PASSED")


def test_submission_wait_is_bounded_by_timeout_and_global_deadline():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "missing.parquet"
        clock = [5.0]

        def now():
            return clock[0]

        def sleep(seconds):
            clock[0] += max(0.5, float(seconds))

        try:
            codegen_module._wait_for_submission_file(
                path,
                previous_signature=None,
                hard_deadline=6.5,
                timeout_s=60,
                poll_interval=0.5,
                now_fn=now,
                sleep_fn=sleep,
            )
        except RuntimeError as exc:
            assert "submission" in str(exc).lower()
        else:
            raise AssertionError("Missing submission did not time out")
        assert clock[0] <= 6.5
    print("Test 15g (bounded submission wait): PASSED")


def test_gateway_base_url_is_normalized_for_sdk_paths():
    """SDK appends /api itself, so the configured base must not end in slash."""
    normalize = codegen_module._normalize_arc_base_url
    assert normalize("http://gateway:8001/") == "http://gateway:8001"
    assert normalize(" http://gateway:8001/// ") == "http://gateway:8001"
    print("Test 15b (gateway URL normalization): PASSED")


def test_available_action_read_failures_are_fail_closed():
    class BrokenObservation:
        @property
        def available_actions(self):
            raise RuntimeError("unreadable action space")

    broken_env = SimpleNamespace(observation_space=BrokenObservation())
    assert codegen_module.engine_action_names(broken_env) == []
    print("Test 15h (available actions fail closed): PASSED")


def test_sdk_action_is_not_executed_when_availability_cannot_be_verified():
    from arcengine import GameState

    class BrokenFrame:
        frame = [[[0]]]
        levels_completed = 0
        state = GameState.NOT_FINISHED

        @property
        def available_actions(self):
            raise RuntimeError("availability unavailable")

    class CountingEnv:
        def __init__(self):
            self.calls = 0

        def step(self, action, data, reasoning):
            self.calls += 1
            return BrokenFrame()

    env = CountingEnv()
    agent = SimpleNamespace(levels_completed=0, actions_taken=0)
    session = GameSession(agent=agent, env=env, game_id="availability-contract")
    session._last_frame_raw = BrokenFrame()
    session.seed_initial_history()
    result = session.step_env({"actions": [{"action": "ACTION3"}]})
    assert not result["executed"]
    assert env.calls == 0
    assert session.action_count == 0
    print("Test 15i (SDK availability verification required): PASSED")


def test_offline_submission_never_falls_back_to_json():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.parquet"
        with patch.dict(sys.modules, {"pandas": None}):
            try:
                codegen_module._generate_submission([], str(path))
            except RuntimeError as exc:
                assert "parquet" in str(exc).lower()
            else:
                raise AssertionError("Missing parquet support was silently accepted")
        assert not path.with_suffix(".json").exists()
    print("Test 15j (no JSON submission fallback): PASSED")


def test_generated_notebook_embeds_agent_source_exactly():
    import generate_notebook as notebook_generator

    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "generated.ipynb"
        with patch.object(notebook_generator, "OUTPUT_NOTEBOOK", str(output)):
            notebook_generator.generate_notebook()
        notebook = json.loads(output.read_text(encoding="utf-8"))

    embedded_cells = [
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if "# === BEGIN EMBEDDED AGENT SOURCE ===" in "".join(cell.get("source", []))
    ]
    assert len(embedded_cells) == 1
    embedded = embedded_cells[0].split(
        "# === BEGIN EMBEDDED AGENT SOURCE ===\n", 1,
    )[1].split("# === END EMBEDDED AGENT SOURCE ===\n", 1)[0]
    source = Path(codegen_module.__file__).read_bytes().decode("utf-8")
    assert embedded.encode("utf-8") == source.encode("utf-8")
    print("Test 15j1 (byte-exact notebook embedding): PASSED")


def test_embedded_source_has_an_explicit_notebook_main_guard():
    source = Path(codegen_module.__file__).read_text(encoding="utf-8")
    assert 'not _env_flag("ARC_NOTEBOOK_EMBEDDED", False)' in source
    print("Test 15j2 (notebook main guard): PASSED")


def test_run_games_fails_closed_when_llm_is_unavailable():
    llm = SimpleNamespace(load=lambda: False, _active_mode=None, stub_mode=True)
    agent = SimpleNamespace(llm=llm)

    with patch.object(
        codegen_module,
        "_run_with_sdk",
        side_effect=AssertionError("SDK runner must not run without an LLM"),
    ), patch.object(
        codegen_module,
        "_run_standalone_test",
        side_effect=AssertionError("standalone fallback must not run"),
        create=True,
    ):
        try:
            codegen_module.run_games(agent=agent)
        except RuntimeError as exc:
            assert "LLM model not available" in str(exc)
        else:
            raise AssertionError("Missing LLM did not abort the production runner")
    print("Test 15k (missing LLM fails closed): PASSED")


def test_windows_workspace_path_is_not_treated_as_kaggle_runtime():
    generator_source = Path("generate_notebook.py").read_text(encoding="utf-8")
    agent_source = Path("code_gen_agent.py").read_text(encoding="utf-8")
    assert "os.path.exists('/kaggle')" not in generator_source
    assert generator_source.count(
        "os.name == 'posix' and os.path.isdir('/kaggle')"
    ) == 5
    assert 'if os.name == "posix" and os.path.isdir("/kaggle")' in agent_source
    assert 'elif KAGGLE:\n    raise RuntimeError("No supported Qwen model' in generator_source
    print("Test 15k1 (strict Kaggle runtime detection): PASSED")


def test_run_games_fails_closed_when_sdk_is_unavailable():
    llm = SimpleNamespace(load=lambda: True, _active_mode="vllm", stub_mode=False)
    agent = SimpleNamespace(llm=llm)

    with patch.dict(sys.modules, {"arc_agi": None, "arcengine": None}), patch.object(
        codegen_module,
        "_run_standalone_test",
        return_value={"status": "standalone_test"},
        create=True,
    ):
        try:
            codegen_module.run_games(agent=agent)
        except RuntimeError as exc:
            assert "ARC-AGI SDK is required" in str(exc)
        else:
            raise AssertionError("Missing SDK entered the standalone fallback")
    print("Test 15l (missing SDK fails closed): PASSED")


def test_no_random_fallback_after_model_failure():
    """A failed model turn must not mutate the game with a guessed action."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.game_id = "test"
    agent.llm.generate = lambda *_args, **_kwargs: _generation_result()
    executed = []

    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda arguments: executed.append(arguments) or {"executed": True},
        current_grid=[[0]],
    )

    assert executed == []
    assert result.step_executed is False
    assert result.retryable_failure is True
    print("Test 12 (no random fallback): PASSED")


def test_stub_generation_never_guesses_an_action():
    """Unavailable inference must fail closed instead of choosing an arbitrary move."""
    llm = LLMInterface(LLMConfig(mode="transformers"))
    llm.stub_mode = True

    result = llm.generate(
        [{"role": "user", "content": "act"}],
    )

    assert result.content == ""
    assert result.tool_calls == []
    assert result.reasoning_content == ""
    print("Test 12b (stub fails closed): PASSED")


def test_identical_no_progress_stops_after_three_turns():
    """Three identical inspection results must stop the outer LLM loop."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=12,
    )
    calls = []

    def inspect_only(*_args, **_kwargs):
        calls.append(len(calls) + 1)
        return _generation_result(
            tool_calls=[{
                "id": f"inspect-{len(calls)}",
                "type": "function",
                "name": "python",
                "arguments": {"code": "result = 1"},
            }],
        )

    agent.llm.generate = inspect_only
    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda _arguments: {"executed": True},
        current_grid=[[0]],
    )

    assert len(calls) == 3
    assert result.step_executed is False
    assert result.retryable_failure is True
    print("Test 12c (identical no-progress early stop): PASSED")


def test_rejected_action_is_not_step_executed():
    """An action result with executed=false must remain retryable."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.game_id = "test"
    agent.llm.generate = lambda *_args, **_kwargs: _generation_result(
        tool_calls=[{"name": "python", "arguments": {"code": 'action(["LEFT"])'}}],
    )

    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=lambda _arguments: {
            "executed": False,
            "error": "action not available",
        },
        current_grid=[[0]],
    )

    assert result.step_executed is False
    assert result.retryable_failure is True
    print("Test 13 (rejected action is not executed): PASSED")


def test_missing_action_callback_is_not_executed():
    """An absent host callback must never be compacted into executed=true."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.llm.generate = lambda *_args, **_kwargs: _generation_result(
        tool_calls=[{"id": "act", "type": "function", "name": "python", "arguments": {"code": "action(['LEFT'])"}}],
    )

    result = agent.analyze(
        valid_actions=["ACTION3"],
        step_env=None,
        current_grid=[[0]],
    )

    assert result.step_executed is False
    assert agent._last_action_result["executed"] is False
    print("Test 14 (missing callback is not executed): PASSED")


def test_agent_counts_every_confirmed_action_in_batch():
    """Agent metrics must count environment steps, not action() invocations."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.llm.generate = lambda *_args, **_kwargs: _generation_result(
        tool_calls=[{
            "id": "batch-count",
            "type": "function",
            "name": "python",
            "arguments": {"code": "action(['LEFT', 'RIGHT', 'LEFT'])"},
        }],
    )

    result = agent.analyze(
        valid_actions=["ACTION3", "ACTION4"],
        current_grid=[[0]],
        step_env=lambda _arguments: {
            "executed": True,
            "executed_count": 3,
            "requested_count": 3,
            "executed_actions": ["LEFT", "RIGHT", "LEFT"],
            "grid": [[1]],
        },
    )

    assert result.step_executed is True
    assert agent.get_stats()["total_actions"] == 3
    print("Test 14a (confirmed batch action count): PASSED")


def test_terminal_followup_action_reports_zero_execution_and_is_not_counted():
    """A second action() after a level boundary must be a terminal no-op."""
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
    )
    agent.frame_history = [[[0]]]
    agent._current_valid_actions = ["ACTION3", "ACTION4"]
    callback_calls = []

    def step_env(arguments):
        callback_calls.append(arguments)
        return {
            "executed": True,
            "action_num": 1,
            "level": 2,
            "score": 1,
            "valid_actions": ["ACTION3", "ACTION4"],
            "board_changed": True,
            "level_completed": True,
            "action_display": "LEFT",
            "requested_count": 1,
            "executed_count": 1,
            "requested_actions": ["LEFT"],
            "executed_actions": ["LEFT"],
            "grid": [[1]],
        }

    agent._step_env_callback = step_env
    sandbox_result = agent._run_python_tool(
        "first = action(['LEFT'])\n"
        "second = action(['RIGHT'])\n"
        "result = [first, second]"
    )

    assert sandbox_result.success is True
    assert len(callback_calls) == 1
    assert len(sandbox_result.action_results) == 2
    assert sandbox_result.action_results[0]["executed"] is True
    assert sandbox_result.action_results[1]["executed"] is False
    assert sandbox_result.action_results[1]["executed_count"] == 0
    assert sandbox_result.action_results[1]["stopped_early"] is True
    assert agent.get_stats()["total_actions"] == 1
    print("Test 14aa (terminal callback guard): PASSED")


def test_game_session_executes_action_batch():
    """The host must execute every requested action in order."""
    from arcengine import GameState

    class FakeFrame:
        def __init__(self, value):
            self.frame = [[[value]]]
            self.levels_completed = 0
            self.available_actions = [3, 4]
            self.state = GameState.NOT_FINISHED

    class FakeEnv:
        def __init__(self):
            self.calls = []

        def step(self, action, data, reasoning):
            self.calls.append((action.value, data))
            return FakeFrame(len(self.calls))

    env = FakeEnv()
    agent = SimpleNamespace(levels_completed=0, actions_taken=0)
    session = GameSession(agent=agent, env=env, game_id="batch")
    session._last_frame_raw = FakeFrame(0)
    session.seed_initial_history()

    result = session.step_env({
        "actions": [
            {"action": "ACTION3"},
            {"action": "ACTION4"},
        ]
    })

    assert env.calls == [(3, {}), (4, {})]
    assert session.action_count == 2
    assert result["executed"] is True
    assert result["requested_count"] == 2
    assert result["executed_count"] == 2
    assert result["executed_actions"] == ["LEFT", "RIGHT"]
    assert result["stopped_early"] is False
    assert [entry["action"] for entry in result["history"]] == ["init", "LEFT", "RIGHT"]
    print("Test 14 (action batch): PASSED")


def _mouse_test_session(env, size=64):
    from arcengine import GameState

    class MouseFrame:
        def __init__(self):
            self.frame = [[[0] * size for _ in range(size)]]
            self.levels_completed = 0
            self.available_actions = [6]
            self.state = GameState.NOT_FINISHED

    frame = MouseFrame()
    if not hasattr(env, "result_frame"):
        env.result_frame = frame
    agent = SimpleNamespace(levels_completed=0, actions_taken=0)
    session = GameSession(agent=agent, env=env, game_id="mouse-contract")
    session._last_frame_raw = frame
    session.seed_initial_history()
    return session


def test_invalid_mouse_never_reaches_sdk():
    class CountingEnv:
        def __init__(self):
            self.calls = []

        def step(self, action, data, reasoning):
            self.calls.append((action.value, data))
            return self.result_frame

    invalid_actions = [
        {"action": "ACTION6"},
        {"action": "ACTION6", "row": 2},
        {"action": "ACTION6", "col": 3},
        {"action": "ACTION6", "row": 2.5, "col": 3},
        {"action": "ACTION6", "row": True, "col": 3},
        {"action": "ACTION6", "x": 3, "y": 2},
        {"action": "ACTION6", "row": -1, "col": 3},
        {"action": "ACTION6", "row": 64, "col": 3},
    ]
    for bad in invalid_actions:
        env = CountingEnv()
        session = _mouse_test_session(env)
        result = session.step_env({"actions": [bad]})
        assert not result["executed"]
        assert result["executed_count"] == 0
        assert env.calls == []
    print("Test 14a1 (invalid MOUSE blocked before SDK): PASSED")


def test_valid_mouse_round_trip_uses_row_col_contract():
    class RecordingEnv:
        def __init__(self):
            self.calls = []

        def step(self, action, data, reasoning):
            self.calls.append((action.value, dict(data)))
            return self.result_frame

    env = RecordingEnv()
    session = _mouse_test_session(env)
    result = session.step_env({
        "actions": [{"action": "ACTION6", "row": 7, "col": 11}],
    })
    assert result["executed"]
    assert env.calls == [(6, {"x": 11, "y": 7})]
    assert result["action_data"] == {"row": 7, "col": 11}
    assert result["action_display"] == "MOUSE(row=7, col=11)"
    print("Test 14a2 (valid MOUSE round trip): PASSED")


def test_none_sdk_result_is_not_a_confirmed_action():
    class NoneReturningEnv:
        def __init__(self):
            self.calls = []

        def step(self, action, data, reasoning):
            self.calls.append((action.value, dict(data)))
            return None

    env = NoneReturningEnv()
    session = _mouse_test_session(env)
    result = session.step_env({
        "actions": [{"action": "ACTION6", "row": 2, "col": 3}],
    })
    assert not result["executed"]
    assert result["executed_count"] == 0
    assert session.action_count == 0
    print("Test 14a3 (None SDK result not confirmed): PASSED")


def test_batch_metadata_keeps_all_requested_actions_after_terminal_prefix():
    """A terminal prefix must not erase the unexecuted tail of the request."""
    from arcengine import GameState

    class FakeFrame:
        def __init__(self, value, levels_completed=0):
            self.frame = [[[value]]]
            self.levels_completed = levels_completed
            self.win_levels = 3
            self.available_actions = [3, 4]
            self.state = GameState.NOT_FINISHED

    class FakeEnv:
        def __init__(self):
            self.calls = []

        def step(self, action, data, reasoning):
            self.calls.append(action.value)
            return FakeFrame(len(self.calls), levels_completed=1)

    env = FakeEnv()
    agent = SimpleNamespace(levels_completed=0, actions_taken=0)
    session = GameSession(agent=agent, env=env, game_id="terminal-prefix")
    session._last_frame_raw = FakeFrame(0, levels_completed=0)
    session.seed_initial_history()

    result = session.step_env({
        "actions": [{"action": "ACTION3"}, {"action": "ACTION4"}],
    })

    assert env.calls == [3]
    assert result["requested_count"] == 2
    assert result["requested_actions"] == ["LEFT", "RIGHT"]
    assert result["executed_count"] == 1
    assert result["executed_actions"] == ["LEFT"]
    assert result["stopped_early"] is True
    assert result["stop_reason"] == "level_completed"
    print("Test 14ac (complete requested-action metadata): PASSED")


def test_sandbox_result_distinguishes_calls_from_confirmed_actions():
    """Tool feedback must not describe terminal no-op calls as executed actions."""
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    result = codegen_module.SandboxResult(
        success=True,
        output="",
        error=None,
        action_results=[
            {"executed": True, "executed_count": 3},
            {"executed": False, "executed_count": 0},
        ],
        result=None,
        elapsed=0.01,
    )

    rendered = agent._format_sandbox_result(result)

    assert "Action calls: 2" in rendered
    assert "Confirmed environment actions: 3" in rendered
    assert "Actions executed: 2" not in rendered
    print("Test 14ad (truthful action-call feedback): PASSED")


def test_action_result_metadata_matches_prompt_contract():
    """Sandbox-visible action metadata must match the fields promised to the model."""
    from arcengine import GameState
    import time

    class FakeFrame:
        def __init__(self, value, levels_completed=0):
            self.frame = [[[value]]]
            self.levels_completed = levels_completed
            self.win_levels = 4
            self.available_actions = [3]
            self.state = GameState.NOT_FINISHED

    class FakeEnv:
        def step(self, action, data, reasoning):
            return FakeFrame(1, levels_completed=1)

    agent = SimpleNamespace(levels_completed=0, actions_taken=0)
    session = GameSession(agent=agent, env=FakeEnv(), game_id="metadata", game_timeout=60)
    session._last_frame_raw = FakeFrame(0, levels_completed=0)
    session.started_at = time.time()
    session.seed_initial_history()

    raw = session.step_env({"actions": [{"action": "ACTION3"}]})
    compact = CodeGenAgent._compact_action_result(raw)

    for key in (
        "reward",
        "state",
        "action_name",
        "action_data",
        "run_elapsed_seconds",
        "time_remaining_seconds",
    ):
        assert key in raw
        assert key in compact
    assert raw["reward"] > 0
    assert raw["state"] == "NOT_FINISHED"
    assert raw["action_name"] == "ACTION3"
    assert raw["action_data"] == {}
    assert raw["time_remaining_seconds"] <= 60
    print("Test 14ab (action metadata contract): PASSED")


def test_game_session_batch_respects_action_limit():
    """A batch must be cut off before an action would exceed max_actions."""
    from arcengine import GameState

    class FakeFrame:
        def __init__(self, value):
            self.frame = [[[value]]]
            self.levels_completed = 0
            self.available_actions = [3, 4]
            self.state = GameState.NOT_FINISHED

    class FakeEnv:
        def __init__(self):
            self.calls = []

        def step(self, action, data, reasoning):
            self.calls.append(action.value)
            return FakeFrame(len(self.calls))

    env = FakeEnv()
    agent = SimpleNamespace(levels_completed=0, actions_taken=0)
    session = GameSession(agent=agent, env=env, game_id="limited", max_actions=1)
    session._last_frame_raw = FakeFrame(0)
    session.seed_initial_history()

    result = session.step_env({
        "actions": [{"action": "ACTION3"}, {"action": "ACTION4"}],
    })

    assert env.calls == [3]
    assert session.action_count == 1
    assert result["executed_count"] == 1
    assert result["stopped_early"] is True
    assert result["stop_reason"] == "action_limit"
    print("Test 14b (batch action limit): PASSED")


def test_game_session_rejects_action_after_global_deadline():
    """No real environment action may start after the notebook deadline."""
    from arcengine import GameState
    import time

    class FakeFrame:
        frame = [[[0]]]
        levels_completed = 0
        available_actions = [3]
        state = GameState.NOT_FINISHED

    class FakeEnv:
        def __init__(self):
            self.calls = 0

        def step(self, action, data, reasoning):
            self.calls += 1
            return FakeFrame()

    env = FakeEnv()
    agent = SimpleNamespace(levels_completed=0, actions_taken=0)
    session = GameSession(
        agent=agent,
        env=env,
        game_id="expired",
        hard_deadline=time.monotonic() - 1,
    )
    session._last_frame_raw = FakeFrame()
    session.seed_initial_history()

    result = session.step_env({"actions": [{"action": "ACTION3"}]})

    assert env.calls == 0
    assert session.action_count == 0
    assert result["executed"] is False
    assert result["stop_reason"] == "global_deadline"
    print("Test 14c (global deadline action guard): PASSED")


def test_game_session_reports_real_win_status_and_agent_stats():
    """A terminal WIN must be visible in per-game validation metrics."""
    from arcengine import GameState

    class WinningFrame:
        frame = [[[1]]]
        levels_completed = 3
        available_actions = []
        state = GameState.WIN

    agent = SimpleNamespace(
        levels_completed=3,
        actions_taken=7,
        _games_completed=0,
        get_stats=lambda: {
            "total_llm_calls": 5,
            "total_sandbox_calls": 4,
            "total_actions": 7,
        },
    )
    session = GameSession(agent=agent, env=SimpleNamespace(), game_id="winner")
    session._last_frame_raw = WinningFrame()
    session.action_count = 7

    result = session.play()

    assert result["status"] == "win"
    assert result["run_complete"] is True
    assert result["agent_stats"]["total_llm_calls"] == 5
    print("Test 14d (WIN observability): PASSED")


def test_end_to_end_sandbox_callback_reaches_win():
    """The real tool/sandbox/session path must be capable of completing a game."""
    from arcengine import GameState

    class FakeFrame:
        def __init__(self, value, state, levels_completed, available_actions):
            self.frame = [[[value]]]
            self.state = state
            self.levels_completed = levels_completed
            self.win_levels = 1
            self.available_actions = available_actions

    class FakeEnv:
        def __init__(self):
            self.calls = []
            self.observation_space = FakeFrame(
                0,
                GameState.NOT_FINISHED,
                levels_completed=0,
                available_actions=[3],
            )

        def step(self, action, data, reasoning):
            self.calls.append((action.value, data))
            self.observation_space = FakeFrame(
                1,
                GameState.WIN,
                levels_completed=1,
                available_actions=[],
            )
            return self.observation_space

    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=1,
        game_timeout=60,
    )
    agent.llm.generate = lambda *_args, **_kwargs: _generation_result(
        tool_calls=[{
            "id": "winning-action",
            "type": "function",
            "name": "python",
            "arguments": {
                "code": (
                    "# World model: LEFT reaches the target\n"
                    "# Plan: execute LEFT once\n"
                    "action(['LEFT'])"
                ),
            },
        }],
    )

    env = FakeEnv()
    session = GameSession(
        agent=agent,
        env=env,
        game_id="end-to-end",
        game_timeout=60,
        max_actions=10,
    )
    session._last_frame_raw = env.observation_space

    result = session.play()

    assert env.calls == [(3, {})]
    assert result["status"] == "win"
    assert result["run_complete"] is True
    assert result["levels_completed"] == 1
    assert result["actions_taken"] == 1
    assert result["agent_stats"]["total_actions"] == 1
    print("Test 14da (end-to-end WIN): PASSED")


def test_run_metrics_aggregate_isolated_game_agents():
    """Summary metrics must aggregate the per-game clones, not the unused prototype."""
    results = [
        {
            "status": "win",
            "levels_completed": 3,
            "actions_taken": 8,
            "elapsed_seconds": 12.5,
            "agent_stats": {
                "total_llm_calls": 4,
                "total_sandbox_calls": 3,
                "total_actions": 8,
                "llm_latency_samples": [1.0, 2.0, 3.0],
                "behavior_telemetry": {"replan_requests": 1},
                "continuation": {"attempts": 2, "successes": 1},
                "memory": {"updates": 3},
                "executable_world_model": {"transition_edges": 4},
                "stop_reason_counts": {"level_completed": 1},
            },
        },
        {
            "status": "game_timeout",
            "levels_completed": 1,
            "actions_taken": 5,
            "elapsed_seconds": 20.0,
            "agent_stats": {
                "total_llm_calls": 7,
                "total_sandbox_calls": 6,
                "total_actions": 5,
                "llm_latency_samples": [4.0, 5.0],
                "behavior_telemetry": {"replan_requests": 2},
                "continuation": {"attempts": 1, "failures": 1},
                "memory": {"updates": 4},
                "executable_world_model": {"transition_edges": 5},
                "stop_reason_counts": {"game_timeout": 1},
            },
        },
    ]

    metrics = codegen_module._aggregate_run_metrics(results, n_games=2, wall_elapsed=21.0)

    assert metrics["wins"] == 1
    assert metrics["status_counts"] == {"game_timeout": 1, "win": 1}
    assert metrics["total_llm_calls"] == 11
    assert metrics["total_sandbox_calls"] == 9
    assert metrics["total_actions"] == 13
    assert metrics["wall_time"] == 21.0
    assert metrics["llm_latency"]["count"] == 5
    assert metrics["llm_latency"]["p50_seconds"] == 3.0
    assert metrics["llm_latency"]["p95_seconds"] == 5.0
    assert metrics["llm_latency"]["max_seconds"] == 5.0
    assert metrics["behavior_telemetry"]["replan_requests"] == 3
    assert metrics["continuation"]["attempts"] == 3
    assert metrics["continuation"]["successes"] == 1
    assert metrics["continuation"]["failures"] == 1
    assert metrics["memory"]["updates"] == 7
    assert metrics["executable_world_model"]["transition_edges"] == 9
    assert metrics["stop_reason_counts"] == {"game_timeout": 1, "level_completed": 1}
    print("Test 14e (clone metrics aggregation): PASSED")


def test_runtime_history_preserves_real_actions_and_intermediate_frames():
    """Sandbox transitions must use exact action/frame pairs, not synthetic step labels."""
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    history = [
        {"action": "init", "grid": [[0]], "level": 1, "step": 0},
        {"action": "ACTION3", "grid": [[1]], "level": 1, "step": 1},
        {"action": "ACTION4", "grid": [[2]], "level": 1, "step": 2},
    ]

    agent._sync_runtime_history(history)
    payload = agent._serialized_runtime_state()

    assert [entry["action"] for entry in payload["history"]] == ["init", "ACTION3", "ACTION4"]
    assert [entry["frame"]["grid"] for entry in payload["history"]] == [[[0]], [[1]], [[2]]]
    assert payload["current_frame"]["grid"] == [[2]]
    print("Test 15 (exact runtime history): PASSED")


def test_last_action_is_derived_from_factual_history_after_a_checkpoint_noop():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._sync_runtime_history([
        {"action": "init", "grid": [[0]], "level": 1, "step": 0, "result": {}},
        {
            "action": "LEFT",
            "grid": [[1]],
            "level": 1,
            "step": 1,
            "result": {"executed": True, "action_display": "LEFT"},
        },
    ])
    agent._last_action_result = {
        "executed": False,
        "checkpoint_reached": True,
        "stop_reason": "tool_action_checkpoint",
        "action_display": None,
    }

    payload = agent._serialized_runtime_state()

    assert payload["last_action"] == "LEFT"
    assert payload["last_action_result"]["stop_reason"] == "tool_action_checkpoint"
    print("Test 15a (factual last action after checkpoint): PASSED")


def test_parallel_game_agents_are_isolated():
    """Concurrent games must never share conversational or frame state."""
    prototype = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm", max_output_tokens=4096),
        max_tool_steps=7,
        sandbox_timeout=11,
        game_timeout=222,
        max_output_tokens=4096,
        temperature=0.3,
    )
    prototype._history_messages.append({"role": "user", "content": "private"})
    prototype.frame_history.append([[1]])

    first = _clone_agent_for_game(prototype)
    second = _clone_agent_for_game(prototype)

    assert first is not second
    assert first.llm is not second.llm
    assert first.llm.config is not second.llm.config
    assert first.max_tool_steps == 7
    assert first.sandbox_timeout == 11
    assert first.game_timeout == 222
    assert first.max_output_tokens == 4096
    assert first.temperature == 0.3
    assert first._history_messages == []
    assert first.frame_history == []
    first._history_messages.append({"role": "user", "content": "first"})
    assert second._history_messages == []
    assert prototype._history_messages == [{"role": "user", "content": "private"}]
    assert CONCURRENCY == 16
    assert 0 < TOTAL_RUNTIME_SECONDS < 9 * 60 * 60
    print("Test 15 (parallel state isolation): PASSED")


def test_system_prompt_thinking():
    """Test 10: SYSTEM_PROMPT references thinking/reasoning."""
    assert "thinking" in SYSTEM_PROMPT.lower() or "reasoning" in SYSTEM_PROMPT.lower()
    print("Test 10 (SYSTEM_PROMPT thinking): PASSED")


def test_llm_generate_transformers_mode():
    """Test 11: LLMInterface generate() in transformers stub mode."""
    config = LLMConfig(mode="transformers")
    llm = LLMInterface(config)
    llm.stub_mode = True  # Force stub mode
    llm._active_mode = "transformers"
    result = llm.generate(
        [{"role": "user", "content": "test"}],
        max_tokens=100,
    )
    assert isinstance(result.content, str)
    assert isinstance(result.tool_calls, list)
    assert isinstance(result.reasoning_content, str)
    print(f"Test 11 (generate transformers stub): PASSED (content={result.content[:50]}...)")


def test_codegen_agent_init():
    """Test 12: CodeGenAgent v3 initialization."""
    config = LLMConfig(mode="transformers")
    agent = CodeGenAgent(llm_config=config)
    assert agent.llm.config.mode == "transformers"
    print("Test 12 (CodeGenAgent v3 init): PASSED")


def test_vllm_mode_config():
    """Test 13: vLLM mode configuration."""
    config = LLMConfig(
        mode="vllm",
        vllm_base_url="http://localhost:8000/v1",
        vllm_model_name="test-model",
    )
    llm = LLMInterface(config)
    assert llm.config.mode == "vllm"
    assert llm.config.vllm_base_url == "http://localhost:8000/v1"
    print("Test 13 (vLLM mode config): PASSED")


def _scripted_frame(value, state, *, levels_completed=0, available=(3, 4), win_levels=3):
    return SimpleNamespace(
        frame=[[[value]]],
        state=state,
        levels_completed=levels_completed,
        win_levels=win_levels,
        available_actions=list(available),
    )


class _ScriptedEnv:
    def __init__(self, initial, frames):
        self.observation_space = initial
        self.frames = list(frames)
        self.calls = []

    def step(self, action, data, reasoning):
        self.calls.append((action.value, dict(data)))
        if not self.frames:
            return self.observation_space
        self.observation_space = self.frames.pop(0)
        return self.observation_space


def test_visible_state_signature_excludes_monotonic_runtime_metadata():
    signature = getattr(codegen_module, "visible_state_signature", None)
    assert signature is not None
    base = signature([[0, 1]], 2, ["ACTION4", "ACTION3"])
    assert base == signature([[0, 1]], 2, ["ACTION3", "ACTION4"])
    assert base != signature([[1, 0]], 2, ["ACTION3", "ACTION4"])
    assert base != signature([[0, 1]], 3, ["ACTION3", "ACTION4"])
    assert base != signature([[0, 1]], 2, ["ACTION3"])
    print("Test 16a (visible-state signature): PASSED")


def test_executable_world_model_confirms_then_invalidates_exact_transition():
    model_type = getattr(codegen_module, "ExecutableWorldModel", None)
    assert model_type is not None
    model = model_type()
    outcome = {
        "board_changed": True,
        "valid_actions_changed": False,
        "level_completed": False,
        "game_over": False,
        "run_complete": False,
    }
    model.observe_transition("pre", "LEFT", "post-a", outcome)
    assert model.predict_transition("pre", "LEFT") is None
    model.observe_transition("pre", "LEFT", "post-a", outcome)
    predicted = model.predict_transition("pre", "LEFT")
    assert predicted is not None
    assert predicted["post_state"] == "post-a"

    model.observe_transition("pre", "LEFT", "post-b", outcome)
    assert model.predict_transition("pre", "LEFT") is None
    assert model.transition_is_ambiguous("pre", "LEFT")
    print("Test 16b (EWM transition falsification): PASSED")


def test_exact_terminal_sequence_requires_two_failures_and_progress_protects_it():
    model_type = getattr(codegen_module, "ExecutableWorldModel", None)
    assert model_type is not None
    model = model_type()
    sequence = ["LEFT", "RIGHT"]
    model.record_sequence_outcome("state-a", sequence, game_over=True)
    assert not model.should_block_sequence("state-a", sequence)
    model.record_sequence_outcome("state-a", sequence, game_over=True)
    assert model.should_block_sequence("state-a", sequence)
    assert not model.should_block_sequence("state-b", sequence)
    assert not model.should_block_sequence("state-a", ["LEFT"])

    model.record_sequence_outcome("state-a", sequence, level_progress=True)
    assert not model.should_block_sequence("state-a", sequence)
    ambiguous = model_type()
    ambiguous.record_sequence_outcome(
        "state-a", sequence, game_over=True, trace=["post-a"],
    )
    ambiguous.record_sequence_outcome(
        "state-a", sequence, game_over=True, trace=["post-b"],
    )
    assert not ambiguous.should_block_sequence("state-a", sequence)
    model.record_sequence_outcome("unchanged", ["RIGHT"], board_changed=False)
    model.record_sequence_outcome("unchanged", ["RIGHT"], board_changed=False)
    assert not model.should_block_sequence("unchanged", ["RIGHT"])
    print("Test 16c (exact terminal outcome ledger): PASSED")


def test_progress_removes_terminal_negative_prompt_evidence():
    model = codegen_module.ExecutableWorldModel()
    sequence = ["LEFT"]
    model.record_sequence_outcome(
        "state-a", sequence, game_over=True, trace=["dead"],
    )
    model.record_sequence_outcome(
        "state-a", sequence, game_over=True, trace=["dead"],
    )
    assert any("GAME_OVER" in line for line in model.context_lines("state-a"))

    model.record_sequence_outcome(
        "state-a", sequence, level_progress=True, trace=["progress"],
    )
    assert not any("GAME_OVER" in line for line in model.context_lines("state-a"))
    print("Test 16c1 (progress clears negative prompt evidence): PASSED")


def test_blocked_terminal_prefix_cannot_be_bypassed_with_an_unreachable_tail():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3, 4))
    env = _ScriptedEnv(
        initial,
        [_scripted_frame(9, GameState.GAME_OVER, available=())],
    )
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="blocked-prefix")
    session._last_frame_raw = initial
    session.seed_initial_history()
    state = codegen_module.visible_state_signature(
        [[0]], 1, ["ACTION3", "ACTION4"],
    )
    for _ in range(2):
        agent._executable_world_model.record_sequence_outcome(
            state,
            ["LEFT"],
            game_over=True,
            trace=["dead"],
        )

    with patch.dict(os.environ, {"ARC_EWM_HARD_BLOCK": "true"}, clear=False):
        result = session.step_env({
            "actions": [{"action": "ACTION3"}, {"action": "ACTION4"}],
        })

    assert env.calls == []
    assert result["executed_count"] == 0
    assert result["deferred_actions"] == ["LEFT", "RIGHT"]
    assert result["stop_reason"] == "repeated_terminal_sequence"
    print("Test 16c2 (blocked prefix cannot be bypassed): PASSED")


def test_terminal_outcome_ledger_is_advisory_when_hard_block_is_disabled():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    next_frame = _scripted_frame(1, GameState.NOT_FINISHED, available=(3,))
    env = _ScriptedEnv(initial, [next_frame])
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="advisory-ledger")
    session._last_frame_raw = initial
    session.seed_initial_history()
    state = codegen_module.visible_state_signature([[0]], 1, ["ACTION3"])
    for _ in range(2):
        agent._executable_world_model.record_sequence_outcome(
            state,
            ["LEFT"],
            game_over=True,
            trace=["dead"],
        )

    with patch.dict(os.environ, {"ARC_EWM_HARD_BLOCK": "false"}, clear=False):
        result = session.step_env({"actions": [{"action": "ACTION3"}]})

    assert len(env.calls) == 1
    assert result["executed_count"] == 1
    print("Test 16c2a (terminal ledger advisory mode): PASSED")


def test_semantic_outcome_memory_switch_disables_ledger_recording():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    next_frame = _scripted_frame(1, GameState.NOT_FINISHED, available=(3,))
    env = _ScriptedEnv(initial, [next_frame])
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="semantic-ablation")
    session._last_frame_raw = initial
    session.seed_initial_history()

    with patch.dict(os.environ, {"ARC_SEMANTIC_OUTCOME_MEMORY": "false"}, clear=False):
        result = session.step_env({"actions": [{"action": "ACTION3"}]})

    assert result["executed_count"] == 1
    assert agent._executable_world_model.stats()["sequence_records"] == 0
    print("Test 16c3 (semantic-ledger ablation): PASSED")


def test_action_list_is_checkpointed_at_16_with_exact_deferred_metadata():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    frames = [
        _scripted_frame((index + 1) % 10, GameState.NOT_FINISHED, available=(3,))
        for index in range(20)
    ]
    env = _ScriptedEnv(initial, frames)
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="call-checkpoint")
    session._last_frame_raw = initial
    session.seed_initial_history()

    requested = [{"action": "ACTION3"} for _ in range(20)]
    with patch.dict(os.environ, {"ARC_ACTION_CALL_LIMIT": "16"}, clear=False):
        result = session.step_env({"actions": requested})

    assert len(env.calls) == 16
    assert result["requested_count"] == 20
    assert result["executed_count"] == 16
    assert result["deferred_count"] == 4
    assert result["deferred_actions"] == ["LEFT"] * 4
    assert result["checkpoint_reached"] is True
    assert result["stopped_early"] is True
    assert result["stop_reason"] == "action_call_checkpoint"
    assert not result.get("error")
    print("Test 16d (16-action call checkpoint): PASSED")


def test_fourteen_action_level_transition_is_not_cut_by_checkpoint():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    frames = [
        _scripted_frame(
            (index + 1) % 10,
            GameState.NOT_FINISHED,
            levels_completed=1 if index == 13 else 0,
            available=(3,),
        )
        for index in range(14)
    ]
    env = _ScriptedEnv(initial, frames)
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="fourteen-step-win")
    session._last_frame_raw = initial
    session.seed_initial_history()

    result = session.step_env({"actions": [{"action": "ACTION3"}] * 14})

    assert len(env.calls) == 14
    assert result["executed_count"] == 14
    assert result["level_completed"] is True
    assert result["stop_reason"] == "level_completed"
    print("Test 16e (14-action transition preserved): PASSED")


def test_valid_action_change_stops_pending_plan_tail():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3, 4))
    first = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    env = _ScriptedEnv(initial, [first])
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="action-space-change")
    session._last_frame_raw = initial
    session.seed_initial_history()

    result = session.step_env({
        "actions": [{"action": "ACTION3"}, {"action": "ACTION3"}],
    })

    assert len(env.calls) == 1
    assert result["executed_count"] == 1
    assert result["deferred_count"] == 1
    assert result["stop_reason"] == "valid_actions_changed"
    assert result["valid_actions_changed"] is True
    print("Test 16f (valid-action checkpoint): PASSED")


def test_python_tool_has_cumulative_32_action_budget_across_calls():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    frames = [
        _scripted_frame((index + 1) % 10, GameState.NOT_FINISHED, available=(3,))
        for index in range(48)
    ]
    env = _ScriptedEnv(initial, frames)
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="tool-checkpoint")
    session._last_frame_raw = initial
    session.seed_initial_history()
    agent._sync_runtime_history(session.history_entries)
    agent._step_env_callback = session.step_env
    agent._current_valid_actions = ["ACTION3"]
    agent.current_level = 1

    with patch.dict(os.environ, {"ARC_TOOL_ACTION_LIMIT": "32"}, clear=False):
        result = agent._run_python_tool(
            "first = action(['LEFT'] * 16)\n"
            "second = action(['LEFT'] * 16)\n"
            "third = action(['LEFT'] * 16)\n"
            "result = [first, second, third]"
        )

    assert result.success
    assert len(env.calls) == 32
    assert len(result.action_results) == 3
    assert result.action_results[-1]["executed_count"] == 0
    assert result.action_results[-1]["deferred_count"] == 16
    assert result.action_results[-1]["checkpoint_reached"] is True
    assert result.action_results[-1]["stop_reason"] == "tool_action_checkpoint"
    print("Test 16g (32-action tool checkpoint): PASSED")


def test_python_tool_limit_sixteen_is_an_independent_ablation():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    frames = [
        _scripted_frame((index + 1) % 10, GameState.NOT_FINISHED, available=(3,))
        for index in range(32)
    ]
    env = _ScriptedEnv(initial, frames)
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="tool-limit-ablation")
    session._last_frame_raw = initial
    session.seed_initial_history()
    agent._sync_runtime_history(session.history_entries)
    agent._step_env_callback = session.step_env
    agent._current_valid_actions = ["ACTION3"]

    with patch.dict(os.environ, {"ARC_TOOL_ACTION_LIMIT": "16"}, clear=False):
        result = agent._run_python_tool(
            "first = action(['LEFT'] * 16)\n"
            "second = action(['LEFT'] * 16)\n"
            "result = [first, second]"
        )

    assert result.success
    assert len(env.calls) == 16
    assert result.action_results[-1]["executed_count"] == 0
    assert result.action_results[-1]["deferred_count"] == 16
    assert result.action_results[-1]["stop_reason"] == "tool_action_checkpoint"
    print("Test 16g1 (16-action tool ablation): PASSED")


def test_auto_reset_atomically_syncs_agent_and_preserves_terminal_result():
    from arcengine import GameState

    terminal = _scripted_frame(9, GameState.GAME_OVER, levels_completed=0, available=())
    reset_frame = _scripted_frame(0, GameState.NOT_FINISHED, levels_completed=0, available=(3,))
    env = _ScriptedEnv(terminal, [reset_frame])
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent.actions_taken = 5
    agent.levels_completed = 7
    agent.current_level = 8
    agent._last_action_result = {"game_over": True, "action_display": "LEFT"}
    session = GameSession(agent=agent, env=env, game_id="reset-sync", action_count=5)
    session._last_frame_raw = terminal
    session.seed_initial_history()

    assert session._execute_auto_reset()

    assert session.action_count == 6
    assert agent.actions_taken == 6
    assert agent.levels_completed == 0
    assert agent.current_level == 1
    assert agent._current_valid_actions == ["ACTION3"]
    assert agent._previous_terminal_result["game_over"] is True
    assert agent._last_action_result["action_display"] == "RESET"
    assert agent._last_action_result["game_over"] is False
    state = agent._serialized_runtime_state()
    assert state["current_frame"]["step"] == 6
    assert state["current_frame"]["level"] == 1
    assert state["current_frame"]["grid"] == [[0]]
    assert state["history"][-1]["action"] == "RESET"
    assert state["valid_actions"] == ["LEFT"]
    assert state["last_action"] == "RESET"
    prompt = json.dumps(agent._build_user_message([[0]]))
    assert "Current level: 1" in prompt
    assert "Environment actions used: 6" in prompt
    print("Test 16h (atomic RESET sync): PASSED")


def test_boundary_state_sync_has_an_independent_rollback_switch():
    from arcengine import GameState

    terminal = _scripted_frame(9, GameState.GAME_OVER, available=())
    reset_frame = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    env = _ScriptedEnv(terminal, [reset_frame])
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    terminal_result = {"game_over": True, "action_display": "LEFT"}
    agent._last_action_result = dict(terminal_result)
    agent._pending_terminal_result = dict(terminal_result)
    session = GameSession(agent=agent, env=env, game_id="boundary-ablation")
    session._last_frame_raw = terminal
    session.seed_initial_history()

    with patch.dict(os.environ, {"ARC_BOUNDARY_STATE_SYNC": "false"}, clear=False):
        assert session._execute_auto_reset()

    assert session._last_grid == [[0]]
    assert agent._previous_terminal_result is None
    assert agent._last_action_result["game_over"] is True
    print("Test 16h1 (boundary-sync ablation): PASSED")


def test_confirmed_transition_prediction_mismatch_stops_plan_tail():
    from arcengine import GameState

    model_type = getattr(codegen_module, "ExecutableWorldModel", None)
    signature = getattr(codegen_module, "visible_state_signature", None)
    assert model_type is not None and signature is not None
    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3, 4))
    actual = _scripted_frame(2, GameState.NOT_FINISHED, available=(3, 4))
    env = _ScriptedEnv(initial, [actual])
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="prediction-mismatch")
    session._last_frame_raw = initial
    session.seed_initial_history()

    pre = signature([[0]], 1, ["ACTION3", "ACTION4"])
    expected_post = signature([[1]], 1, ["ACTION3", "ACTION4"])
    expected_outcome = {
        "board_changed": True,
        "valid_actions_changed": False,
        "level_completed": False,
        "game_over": False,
        "run_complete": False,
    }
    agent._executable_world_model.observe_transition(
        pre, "LEFT", expected_post, expected_outcome,
    )
    agent._executable_world_model.observe_transition(
        pre, "LEFT", expected_post, expected_outcome,
    )

    result = session.step_env({
        "actions": [{"action": "ACTION3"}, {"action": "ACTION4"}],
    })

    assert len(env.calls) == 1
    assert result["executed_actions"] == ["LEFT"]
    assert result["deferred_actions"] == ["RIGHT"]
    assert result["prediction_mismatch"] is True
    assert result["stop_reason"] == "prediction_mismatch"
    assert agent._executable_world_model.predict_transition(pre, "LEFT") is None
    print("Test 16i (prediction mismatch checkpoint): PASSED")


def test_sandbox_execute_plan_verifies_model_prediction_each_action():
    calls = []
    next_state = _sandbox_contract_state(with_action=True)

    def handler(actions):
        calls.append(actions)
        return {
            "type": "action_result",
            "action_result": {
                "executed": True,
                "executed_count": 1,
                "requested_count": 1,
                "board_changed": True,
                "valid_actions": ["RIGHT"],
                "game_over": False,
                "run_complete": False,
                "level_completed": False,
            },
            "state": next_state,
        }

    result = codegen_module.run_sandboxed_python(
        "def predict(frame, action_name):\n"
        "    return {'board_changed': False, 'terminal': 'none'}\n"
        "result = execute_plan(['RIGHT', 'RIGHT'], predict_fn=predict, checkpoint=4)",
        initial_state=_sandbox_contract_state(with_action=False),
        action_handler=handler,
    )

    assert result.success
    assert len(calls) == 1
    assert result.result["prediction_mismatch"] is True
    assert result.result["executed_count"] == 1
    assert result.result["deferred_count"] == 1
    print("Test 16j (sandbox executable predictor): PASSED")


def test_sandbox_execute_plan_rejects_unknown_prediction_schema():
    calls = []
    next_state = _sandbox_contract_state(with_action=True)

    def handler(actions):
        calls.append(actions)
        return {
            "type": "action_result",
            "action_result": {
                "executed": True,
                "executed_count": 1,
                "requested_count": 1,
                "board_changed": True,
                "valid_actions": ["RIGHT"],
                "game_over": False,
                "run_complete": False,
                "level_completed": False,
            },
            "state": next_state,
        }

    result = codegen_module.run_sandboxed_python(
        "def predict(frame, action_name):\n"
        "    return {'unsupported_guess': 'safe'}\n"
        "result = execute_plan(['RIGHT', 'RIGHT', 'RIGHT'], predict_fn=predict, checkpoint=4)",
        initial_state=_sandbox_contract_state(with_action=False),
        action_handler=handler,
    )

    assert result.success
    assert len(calls) == 1
    assert result.result["prediction_mismatch"] is True
    assert result.result["executed_count"] == 1
    assert result.result["deferred_count"] == 2
    assert any(
        str(field).startswith("invalid_prediction")
        for field in result.result["mismatch_fields"]
    )
    print("Test 16j1 (prediction schema fail-closed): PASSED")


def test_sandbox_execute_plan_stops_when_the_first_action_is_rejected():
    calls = []
    unchanged_state = _sandbox_contract_state(with_action=False)

    def handler(actions):
        calls.append(actions)
        return {
            "type": "action_result",
            "action_result": {
                "executed": False,
                "executed_count": 0,
                "requested_count": 1,
                "error": "Action RIGHT not available",
                "stop_reason": "invalid_action",
            },
            "state": unchanged_state,
        }

    result = codegen_module.run_sandboxed_python(
        "result = execute_plan(['RIGHT', 'RIGHT'], checkpoint=4)",
        initial_state=unchanged_state,
        action_handler=handler,
    )

    assert result.success
    assert len(calls) == 1
    assert result.result["executed_count"] == 0
    assert result.result["deferred_count"] == 2
    assert result.result["stop_reason"] == "invalid_action"
    print("Test 16j1a (rejected action stops plan): PASSED")


def test_tool_budget_merges_host_and_outer_deferred_actions_without_overwriting_reason():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3, 4))
    same_actions = _scripted_frame(1, GameState.NOT_FINISHED, available=(3, 4))
    changed_actions = _scripted_frame(2, GameState.NOT_FINISHED, available=(3,))
    env = _ScriptedEnv(initial, [same_actions, changed_actions])
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="nested-checkpoints")
    session._last_frame_raw = initial
    session.seed_initial_history()
    agent._step_env_callback = session.step_env

    with patch.dict(os.environ, {"ARC_TOOL_ACTION_LIMIT": "4"}, clear=False):
        result = agent._run_python_tool(
            "first = action(['LEFT'])\n"
            "second = action(['LEFT'] * 5)\n"
            "result = [first, second]"
        )

    assert result.success
    assert len(env.calls) == 2
    second = result.action_results[-1]
    assert second["requested_count"] == 5
    assert second["executed_count"] == 1
    assert second["deferred_count"] == 4
    assert second["deferred_actions"] == ["LEFT"] * 4
    assert second["stop_reason"] == "valid_actions_changed"
    print("Test 16j2 (nested checkpoint metadata): PASSED")


def test_model_requested_reset_is_rejected_before_sdk():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    env = _ScriptedEnv(
        initial,
        [_scripted_frame(0, GameState.NOT_FINISHED, available=(3,))],
    )
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="model-reset")
    session._last_frame_raw = initial
    session.seed_initial_history()

    result = session.step_env({"actions": [{"action": "RESET"}]})

    assert env.calls == []
    assert result["executed"] is False
    assert result["executed_count"] == 0
    assert result["deferred_actions"] == ["RESET"]
    assert "automatic" in result["error"].lower()
    print("Test 16j3 (model RESET blocked): PASSED")


def test_terminal_guard_precedes_tool_checkpoint_and_preserves_game_over_for_reset():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    terminal = _scripted_frame(9, GameState.GAME_OVER, available=())
    reset_frame = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    env = _ScriptedEnv(initial, [terminal, reset_frame])
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="terminal-priority")
    session._last_frame_raw = initial
    session.seed_initial_history()
    agent._step_env_callback = session.step_env

    result = agent._run_python_tool(
        "first = action(['LEFT'])\n"
        "second = action(['LEFT'])\n"
        "result = [first, second]"
    )

    assert result.success
    assert len(env.calls) == 1
    assert len(result.action_results) == 2
    assert result.action_results[-1]["game_over"] is True
    assert result.action_results[-1]["stop_reason"] == "previous_game_over"
    assert agent._last_action_result["game_over"] is True

    assert session._execute_auto_reset()
    assert len(env.calls) == 2
    assert agent._previous_terminal_result["game_over"] is True
    print("Test 16j4 (terminal priority and reset evidence): PASSED")


def test_request_visible_suffix_is_the_only_persisted_history():
    config = LLMConfig(mode="vllm", context_window=16384)
    agent = CodeGenAgent(
        llm_config=config,
        max_tool_steps=1,
        max_output_tokens=4096,
    )
    old_blob = "OLD_SENTINEL-" + ("x" * 50000)
    agent._history_messages = [
        {"role": "user", "content": old_blob},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "old-call",
                "type": "function",
                "function": {"name": "python", "arguments": '{"code":"print(1)"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "old-call", "content": "old result"},
        {"role": "user", "content": "recent state"},
    ]
    seen = []

    def fake_generate(messages, **_kwargs):
        seen.append(json.loads(json.dumps(messages)))
        return _generation_result(tool_calls=[{
            "id": "visible-action",
            "type": "function",
            "name": "python",
            "arguments": {"code": "action(['RIGHT'])"},
        }])

    agent.llm.generate = fake_generate
    result = agent.analyze(
        current_grid=[[0]],
        valid_actions=["ACTION4"],
        step_env=_confirmed_right_step,
    )

    assert result.step_executed
    assert len(seen) == 1
    assert "OLD_SENTINEL" not in json.dumps(seen[0])
    assert "OLD_SENTINEL" not in json.dumps(agent._history_messages)
    for index, message in enumerate(agent._history_messages):
        if message.get("role") == "tool":
            assert index > 0 and agent._history_messages[index - 1].get("role") == "assistant"
    print("Test 16k (request-visible persisted history): PASSED")


def test_repeated_exact_terminal_sequence_is_blocked_before_sdk_on_third_attempt():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(3,))
    env = _ScriptedEnv(initial, [])
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="terminal-block")
    session._last_frame_raw = initial
    session.seed_initial_history()
    state = codegen_module.visible_state_signature([[0]], 1, ["ACTION3"])
    agent._executable_world_model.record_sequence_outcome(
        state, ["LEFT"], game_over=True,
    )
    agent._executable_world_model.record_sequence_outcome(
        state, ["LEFT"], game_over=True,
    )

    with patch.dict(os.environ, {"ARC_EWM_HARD_BLOCK": "true"}, clear=False):
        result = session.step_env({"actions": [{"action": "ACTION3"}]})

    assert env.calls == []
    assert result["executed_count"] == 0
    assert result["deferred_actions"] == ["LEFT"]
    assert result["stop_reason"] == "repeated_terminal_sequence"
    print("Test 16l (third exact terminal sequence blocked): PASSED")


def _actionful_no_progress_result(action="RIGHT", trace="same"):
    return codegen_module.SandboxResult(
        success=True,
        output="",
        error=None,
        action_results=[{
            "executed": True,
            "executed_count": 1,
            "executed_actions": [action],
            "board_changed": False,
            "valid_actions_changed": False,
            "level_completed": False,
            "game_over": False,
            "run_complete": False,
            "stop_reason": "",
        }],
        host_action_trace=[{"digest": trace}],
    )


def test_actionful_replay_default_off_only_observes():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    state = codegen_module.visible_state_signature([[0]], 1, ["ACTION4"])
    code_hash = codegen_module.hashlib.sha1(b"action(['RIGHT'])").hexdigest()
    key = (state, code_hash)
    agent._observe_actionful_program(key, _actionful_no_progress_result())
    agent._observe_actionful_program(key, _actionful_no_progress_result())

    with patch.dict(os.environ, {"ARC_ACTIONFUL_REPLAY_REPLAN": "false"}, clear=False):
        assert agent._maybe_request_actionful_replan(key) is None

    stats = agent.get_stats()["behavior_telemetry"]
    assert stats["actionful_code_executions"] == 2
    assert stats["same_code_executions"] == 1
    assert stats["exact_actionful_repeats"] == 1
    assert stats["eligible_proposals"] == 1
    assert stats["replan_requests"] == 0
    print("Test 16m0 (default-off actionful replay telemetry): PASSED")


def test_actionful_replan_is_one_shot_and_never_replays_on_host():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=2,
    )
    agent.game_id = "sensitive-game-id"
    state = codegen_module.visible_state_signature([[0]], 1, ["ACTION4"])
    code = "action(['RIGHT'])"
    key = (state, codegen_module.hashlib.sha1(code.encode()).hexdigest())
    agent._observe_actionful_program(key, _actionful_no_progress_result())
    agent._observe_actionful_program(key, _actionful_no_progress_result())
    requests = []

    def fake_generate(messages, **_kwargs):
        requests.append(json.loads(json.dumps(messages)))
        return _generation_result(tool_calls=[{
            "id": f"same-{len(requests)}",
            "type": "function",
            "name": "python",
            "arguments": {"code": code},
        }])

    executed = []

    def step_env(_arguments):
        executed.append("RIGHT")
        return {
            "executed": True,
            "executed_count": 1,
            "executed_actions": ["RIGHT"],
            "grid": [[0]],
            "valid_actions": ["ACTION4"],
            "board_changed": False,
            "level_completed": False,
            "game_over": False,
            "run_complete": False,
            "transition_trace": [{"same": True}],
            "history": [],
        }

    agent.llm.generate = fake_generate
    with patch.dict(os.environ, {"ARC_ACTIONFUL_REPLAY_REPLAN": "true"}, clear=False):
        result = agent.analyze(
            current_grid=[[0]],
            valid_actions=["ACTION4"],
            step_env=step_env,
        )

    assert result.step_executed
    assert executed == ["RIGHT"]
    assert agent.get_stats()["total_sandbox_calls"] == 1
    behavior = agent.get_stats()["behavior_telemetry"]
    assert behavior["replan_requests"] == 1
    assert behavior["bypass_executions"] == 1
    first_replan_result = next(
        message["content"]
        for message in requests[1]
        if message.get("role") == "tool"
    )
    assert "No environment action was executed" in first_replan_result
    assert "sensitive-game-id" not in first_replan_result
    assert "RIGHT" not in first_replan_result
    assert "row" not in first_replan_result and "col" not in first_replan_result
    print("Test 16m1 (one-shot actionful re-plan bypass): PASSED")


def test_actionful_replan_preserves_hidden_counter_progress():
    agent = CodeGenAgent(
        llm_config=LLMConfig(mode="vllm"),
        max_tool_steps=2,
    )
    calls = []

    def fake_generate(_messages, **_kwargs):
        return _generation_result(tool_calls=[{
            "id": f"hidden-{len(calls)}",
            "type": "function",
            "name": "python",
            "arguments": {"code": "action(['RIGHT'])"},
        }])

    def step_env(_arguments):
        calls.append("RIGHT")
        progress = len(calls) == 3
        return {
            "executed": True,
            "executed_count": 1,
            "executed_actions": ["RIGHT"],
            "grid": [[0]],
            "valid_actions": ["ACTION4"],
            "board_changed": False,
            "level_completed": progress,
            "game_over": False,
            "run_complete": False,
            "stop_reason": "level_completed" if progress else None,
            "transition_trace": [{"same_visible_transition": True}],
            "history": [],
        }

    agent.llm.generate = fake_generate
    with patch.dict(os.environ, {"ARC_ACTIONFUL_REPLAY_REPLAN": "true"}, clear=False):
        first = agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"], step_env=step_env)
        second = agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"], step_env=step_env)
        third = agent.analyze(current_grid=[[0]], valid_actions=["ACTION4"], step_env=step_env)

    assert first.step_executed and second.step_executed and third.step_executed
    assert calls == ["RIGHT", "RIGHT", "RIGHT"]
    behavior = agent.get_stats()["behavior_telemetry"]
    assert behavior["replan_requests"] == 1
    assert behavior["bypass_executions"] == 1
    print("Test 16m2 (hidden counter survives re-plan): PASSED")


def test_actionful_replay_contradiction_cancels_eligibility():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    state = codegen_module.visible_state_signature([[0]], 1, ["ACTION4"])
    key = (state, "code-hash")
    agent._observe_actionful_program(key, _actionful_no_progress_result(trace="a"))
    agent._observe_actionful_program(key, _actionful_no_progress_result(trace="b"))

    with patch.dict(os.environ, {"ARC_ACTIONFUL_REPLAY_REPLAN": "true"}, clear=False):
        assert agent._maybe_request_actionful_replan(key) is None

    behavior = agent.get_stats()["behavior_telemetry"]
    assert behavior["contradictory_outcomes"] == 1
    assert behavior["replan_requests"] == 0
    print("Test 16m3 (contradiction cancels re-plan): PASSED")


def test_hidden_counter_no_change_actions_remain_executable_until_progress():
    from arcengine import GameState

    initial = _scripted_frame(0, GameState.NOT_FINISHED, available=(4,))
    frames = [
        _scripted_frame(0, GameState.NOT_FINISHED, available=(4,)),
        _scripted_frame(0, GameState.NOT_FINISHED, available=(4,)),
        _scripted_frame(
            0,
            GameState.NOT_FINISHED,
            levels_completed=1,
            available=(4,),
        ),
    ]
    env = _ScriptedEnv(initial, frames)
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    session = GameSession(agent=agent, env=env, game_id="hidden-counter")
    session._last_frame_raw = initial
    session.seed_initial_history()

    first = session.step_env({"actions": [{"action": "ACTION4"}]})
    second = session.step_env({"actions": [{"action": "ACTION4"}]})
    third = session.step_env({"actions": [{"action": "ACTION4"}]})

    assert len(env.calls) == 3
    assert first["executed_count"] == 1
    assert second["executed_count"] == 1
    assert third["executed_count"] == 1
    assert third["level_completed"] is True
    state = codegen_module.visible_state_signature([[0]], 1, ["ACTION4"])
    assert not agent._executable_world_model.should_block_sequence(state, ["RIGHT"])
    print("Test 16m (hidden counter repetition preserved): PASSED")


if __name__ == "__main__":
    tests = [
        test_import,
        test_format_grid,
        test_segmentation,
        test_segmentation_includes_background_and_translation_invariant_hash,
        test_segmentation_adjacency_is_exact_shared_edge,
        test_segmentation_hash_uses_every_pixel_beyond_eighty,
        test_segmentation_uses_complement_flood_fill_nesting_tree,
        test_segmentation_exact_default_and_legacy_ablation_switch,
        test_action_mapping,
        test_llm_config_v3,
        test_v17_primary_output_budget_and_prompt_discipline,
        test_vllm_result_preserves_finish_reason_usage_and_reasoning,
        test_v15_runtime_defaults_and_multimodal_scale,
        test_python_tool_definition,
        test_sandbox_predefines_result_and_truthful_initial_action_fields,
        test_runtime_objects_match_documented_attribute_contract,
        test_runtime_rejects_misleading_frame_and_history_aliases,
        test_scientist_note_is_extracted_only_from_leading_comments,
        test_partial_world_model_update_preserves_unmentioned_fields,
        test_level_transition_clears_level_memory_but_preserves_cross_level_notes,
        test_step_summary_counts_exact_actions_and_boundary_flags,
        test_comment_memory_persists_across_analyze_calls_without_game_id_prompt,
        test_v15_components_can_be_disabled_for_ablation,
        test_typed_world_model_has_an_independent_ablation_switch,
        test_legacy_world_model_switch_remains_a_hard_rollback,
        test_confirmed_rules_require_a_matching_transition_citation,
        test_confirmed_rules_cannot_overclaim_beyond_cited_observations,
        test_confirmed_rule_constraints_may_use_semicolons_inside_the_citation,
        test_downgraded_rule_is_retained_when_hypothesis_memory_is_full,
        test_explicit_memory_tombstones_clear_stale_beliefs,
        test_detect_mode_transformers,
        test_detect_mode_auto,
        test_parse_tool_calls,
        test_strict_tool_recovery_rejects_unwrapped_markdown_and_bare_code,
        test_parse_tool_calls_inside_think_tags,
        test_reasoning_markup_recovery_executes_tool,
        test_content_markup_is_not_duplicated_in_persisted_assistant_text,
        test_reasoning_discussion_is_not_executed_as_bare_code,
        test_empty_tool_arguments_return_native_tool_error,
        test_host_syntax_validation_returns_native_tool_error_before_sandbox,
        test_vllm_required_payload_and_timeout,
        test_vllm_optional_seed_is_strict_and_absent_by_default,
        test_vllm_latency_is_sampled_without_changing_response,
        test_vllm_transport_timeout_raises_typed_failure,
        test_vllm_context_overflow_forces_complete_history_reduction_and_retries,
        test_length_stop_invokes_one_non_thinking_tool_continuation,
        test_normal_tool_call_never_invokes_length_continuation,
        test_empty_reasoning_length_stop_continues_from_original_context,
        test_length_continuation_keeps_primary_content_when_reasoning_is_empty,
        test_failed_length_continuation_is_finite_and_preserves_bounded_checkpoint,
        test_length_continuation_transport_failure_preserves_primary_checkpoint,
        test_native_tool_history_is_preserved_between_tool_calls,
        test_thinking_only_followup_preserves_full_reasoning_with_request_key,
        test_request_history_is_trimmed_by_budget_without_breaking_tool_pairs,
        test_single_user_turn_trims_oldest_complete_tool_exchanges,
        test_request_budget_includes_tool_schema_and_choice,
        test_persistent_history_is_bounded_by_assistant_turns,
        test_persisted_native_history_starts_with_user_and_has_complete_tool_pairs,
        test_distinct_inspections_are_not_treated_as_stalls,
        test_identical_failed_code_is_blocked_across_analyze_calls,
        test_state_change_allows_same_failed_code_again,
        test_action_number_change_releases_failed_code_in_same_visible_state,
        test_confirmed_action_code_is_never_blacklisted_for_unchanged_grid,
        test_memory_telemetry_logs_shape_not_content,
        test_analyzer_checks_stop_between_llm_requests,
        test_llm_timeout_aborts_turn_without_polluting_history,
        test_runtime_budget_starts_at_notebook_start_and_scales_game_cap,
        test_submission_finalization_deadline_extends_beyond_gameplay_cutoff,
        test_competition_rerun_uses_best_sdk_mode,
        test_rerun_truthy_values_and_false_values,
        test_unknown_nonempty_rerun_value_fails_closed,
        test_actual_placeholder_signature_is_rejected,
        test_changed_valid_submission_is_waited_for_and_validated,
        test_submission_wait_ignores_partial_parquet_until_valid,
        test_submission_schema_rejects_null_nonboolean_and_nonfinite_values,
        test_submission_wait_is_bounded_by_timeout_and_global_deadline,
        test_gateway_base_url_is_normalized_for_sdk_paths,
        test_available_action_read_failures_are_fail_closed,
        test_sdk_action_is_not_executed_when_availability_cannot_be_verified,
        test_offline_submission_never_falls_back_to_json,
        test_generated_notebook_embeds_agent_source_exactly,
        test_embedded_source_has_an_explicit_notebook_main_guard,
        test_run_games_fails_closed_when_llm_is_unavailable,
        test_windows_workspace_path_is_not_treated_as_kaggle_runtime,
        test_run_games_fails_closed_when_sdk_is_unavailable,
        test_no_random_fallback_after_model_failure,
        test_stub_generation_never_guesses_an_action,
        test_identical_no_progress_stops_after_three_turns,
        test_rejected_action_is_not_step_executed,
        test_missing_action_callback_is_not_executed,
        test_agent_counts_every_confirmed_action_in_batch,
        test_terminal_followup_action_reports_zero_execution_and_is_not_counted,
        test_game_session_executes_action_batch,
        test_invalid_mouse_never_reaches_sdk,
        test_valid_mouse_round_trip_uses_row_col_contract,
        test_none_sdk_result_is_not_a_confirmed_action,
        test_batch_metadata_keeps_all_requested_actions_after_terminal_prefix,
        test_sandbox_result_distinguishes_calls_from_confirmed_actions,
        test_action_result_metadata_matches_prompt_contract,
        test_game_session_batch_respects_action_limit,
        test_game_session_rejects_action_after_global_deadline,
        test_game_session_reports_real_win_status_and_agent_stats,
        test_end_to_end_sandbox_callback_reaches_win,
        test_run_metrics_aggregate_isolated_game_agents,
        test_runtime_history_preserves_real_actions_and_intermediate_frames,
        test_last_action_is_derived_from_factual_history_after_a_checkpoint_noop,
        test_parallel_game_agents_are_isolated,
        test_system_prompt_thinking,
        test_llm_generate_transformers_mode,
        test_codegen_agent_init,
        test_vllm_mode_config,
        test_game_over_preserves_verified_memory_and_clears_only_goal_and_plan,
        test_visible_state_signature_excludes_monotonic_runtime_metadata,
        test_executable_world_model_confirms_then_invalidates_exact_transition,
        test_exact_terminal_sequence_requires_two_failures_and_progress_protects_it,
        test_progress_removes_terminal_negative_prompt_evidence,
        test_blocked_terminal_prefix_cannot_be_bypassed_with_an_unreachable_tail,
        test_terminal_outcome_ledger_is_advisory_when_hard_block_is_disabled,
        test_semantic_outcome_memory_switch_disables_ledger_recording,
        test_action_list_is_checkpointed_at_16_with_exact_deferred_metadata,
        test_fourteen_action_level_transition_is_not_cut_by_checkpoint,
        test_valid_action_change_stops_pending_plan_tail,
        test_python_tool_has_cumulative_32_action_budget_across_calls,
        test_python_tool_limit_sixteen_is_an_independent_ablation,
        test_auto_reset_atomically_syncs_agent_and_preserves_terminal_result,
        test_boundary_state_sync_has_an_independent_rollback_switch,
        test_confirmed_transition_prediction_mismatch_stops_plan_tail,
        test_sandbox_execute_plan_verifies_model_prediction_each_action,
        test_sandbox_execute_plan_rejects_unknown_prediction_schema,
        test_sandbox_execute_plan_stops_when_the_first_action_is_rejected,
        test_tool_budget_merges_host_and_outer_deferred_actions_without_overwriting_reason,
        test_model_requested_reset_is_rejected_before_sdk,
        test_terminal_guard_precedes_tool_checkpoint_and_preserves_game_over_for_reset,
        test_request_visible_suffix_is_the_only_persisted_history,
        test_repeated_exact_terminal_sequence_is_blocked_before_sdk_on_third_attempt,
        test_hidden_counter_no_change_actions_remain_executable_until_progress,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"FAILED: {test.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    if failed == 0:
        print("ALL TESTS PASSED!")
    else:
        raise SystemExit(1)

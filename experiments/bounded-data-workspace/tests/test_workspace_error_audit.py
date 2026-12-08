import json

from audit_workspace_errors import assigned_names, audit


def entry(code, result):
    calls = [{'function': {'name': 'python', 'arguments': json.dumps({'code': code})}}]
    return '\n[MODEL RESPONSE META]\nraw_tool_calls:\n' + json.dumps(calls) + '\n[TOOL CALL: python]\n' + code + '\n[TOOL RESULT: python]\n' + result + '\n'


def test_only_module_data_bindings_are_counted():
    names = assigned_names('squares = []\ndef helper():\n    missing = 4\nxs = [i for i in range(3)]\n')
    assert names == {'squares': 'data_binding', 'helper': 'function_definition', 'xs': 'data_binding'}


def test_raw_json_is_counted_once_and_feedback_fields_are_anchored():
    text = '[USER PROMPT]\nCurrent state: step 1, level 3.\n'
    text += entry('squares = []', 'ok')
    text += entry('print(squares)', "NameError: name 'squares' is not defined\nobserved_action_effects: {}\nquoted observed_action_effects: {}")
    result = audit(text)
    assert result['python_calls'] == result['python_results'] == 2
    assert result['call_result_alignment_ok']
    assert result['observed_action_effects_anchored_fields'] == 1
    assert result['name_errors'] == [{'name': 'squares', 'call_index': 2, 'prompt_level': 3,
        'prior_syntactic_binding': True, 'same_known_prompt_level': True,
        'prior_binding_kind': 'data_binding', 'calls_since_binding': 1}]


def test_missing_result_or_broken_json_is_explicit():
    result = audit('[MODEL RESPONSE META]\nraw_tool_calls:\nbad\n[TOOL RESULT: python]\nunknown\n')
    assert result['invalid_call_json_blocks'] == 1
    assert result['unmatched_results'] == 1
    assert not result['call_result_alignment_ok']


def test_different_level_is_not_same_level_opportunity():
    text = '[USER PROMPT]\nCurrent state: step 1, level 3.\n' + entry('cached = 1', 'ok')
    text += '[USER PROMPT]\nCurrent state: step 8, level 4.\n'
    text += entry('print(cached)', "NameError: name 'cached' is not defined")
    result = audit(text)
    assert result['name_errors'][0]['prior_syntactic_binding']
    assert not result['name_errors'][0]['same_known_prompt_level']

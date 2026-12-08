"""Mine existing text traces without executing model code or spending GPU time.

These heterogeneous public runs are observational. A prior syntactic definition
does not establish execution, retainability, reset continuity or a score gain.
"""
import argparse
import ast
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import re

HEADERS = re.compile(r'^\[(SYSTEM PROMPT|USER PROMPT|ANALYZER STATUS|MODEL RESPONSE META|THINKING|TOOL CALL: python|TOOL RESULT: python)\]\s*$', re.M)
NAME_ERROR = re.compile(r"^NameError: name '([^']+)' is not defined\s*$", re.M)
ERROR = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)): ', re.M)


def assigned_names(source):
    class Visitor(ast.NodeVisitor):
        def __init__(self): self.names = {}
        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Store): self.names[node.id] = 'data_binding'
        def visit_FunctionDef(self, node): self.names[node.name] = 'function_definition'
        visit_AsyncFunctionDef = visit_FunctionDef
        def visit_ClassDef(self, node): self.names[node.name] = 'class_definition'
        def visit_Lambda(self, node): pass
        # Comprehension targets do not bind module variables in Python 3.
        def visit_ListComp(self, node): pass
        visit_SetComp = visit_ListComp
        visit_DictComp = visit_ListComp
        visit_GeneratorExp = visit_ListComp
    visitor = Visitor(); visitor.visit(ast.parse(source))
    return visitor.names


def audit(text):
    headers = list(HEADERS.finditer(text))
    calls, results, invalid_json, invalid_python = 0, 0, 0, 0
    unmatched, level = 0, None
    pending, previous = deque(), {}
    findings, errors = [], Counter()
    anchored_effects = 0
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        block = text[header.end():end]
        label = header.group(1)
        if label == 'USER PROMPT':
            state = re.search(r'^Current state: step [0-9]+, level ([0-9]+)\.', block, re.M)
            level = int(state.group(1)) if state else None
        elif label == 'MODEL RESPONSE META':
            marker = re.search(r'^raw_tool_calls:\s*', block, re.M)
            if not marker: continue
            try:
                raw, _ = json.JSONDecoder().raw_decode(block[marker.end():].lstrip())
                if not isinstance(raw, list): raise ValueError('raw calls not list')
                for call in raw:
                    function = call.get('function', {})
                    if function.get('name') != 'python': continue
                    arguments = function.get('arguments')
                    args = json.loads(arguments) if isinstance(arguments, str) else arguments
                    code = args['code']
                    if not isinstance(code, str): raise ValueError('non-text code')
                    calls += 1
                    pending.append((calls, level, code))
            except (ValueError, KeyError, TypeError, AttributeError):
                invalid_json += 1
        elif label == 'TOOL RESULT: python':
            results += 1
            anchored_effects += len(re.findall(r'^observed_action_effects:', block, re.M))
            classes = ERROR.findall(block)
            if classes: errors[classes[-1]] += 1
            if not pending:
                unmatched += 1
                continue
            call_index, call_level, code = pending.popleft()
            for name in NAME_ERROR.findall(block):
                prior = previous.get(name)
                findings.append({'name': name, 'call_index': call_index,
                    'prompt_level': call_level, 'prior_syntactic_binding': prior is not None,
                    'same_known_prompt_level': bool(prior and call_level is not None and prior['level'] == call_level),
                    'prior_binding_kind': prior['kind'] if prior else None,
                    'calls_since_binding': call_index - prior['call'] if prior else None})
            try:
                defined = assigned_names(code)
            except SyntaxError:
                invalid_python += 1
                defined = {}
            for name, kind in defined.items():
                previous[name] = {'call': call_index, 'level': call_level, 'kind': kind}
    return {'python_calls': calls, 'python_results': results,
            'unmatched_results': unmatched, 'unmatched_calls': len(pending),
            'invalid_call_json_blocks': invalid_json, 'invalid_python_snippets': invalid_python,
            'error_result_counts': dict(errors), 'name_errors': findings,
            'observed_action_effects_anchored_fields': anchored_effects,
            'call_result_alignment_ok': calls == results and not pending and not unmatched and not invalid_json}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    files = []
    for path in sorted(args.reports.glob('**/transcripts/*.txt')):
        if path.stat().st_size > 8 * 1024 * 1024:
            raise RuntimeError('Unexpectedly large text trace; select it explicitly after inspection')
        payload = path.read_bytes()
        record = audit(payload.decode('utf-8'))
        files.append({'path': str(path.relative_to(args.reports)),
                      'sha256': hashlib.sha256(payload).hexdigest(), **record})
    totals = Counter()
    for record in files:
        for key in ('python_calls', 'python_results', 'observed_action_effects_anchored_fields',
                    'invalid_call_json_blocks', 'unmatched_calls', 'unmatched_results'):
            totals[key] += record[key]
        totals['name_error_results'] += len(record['name_errors'])
        totals['with_prior_syntactic_binding'] += sum(r['prior_syntactic_binding'] for r in record['name_errors'])
        totals['same_known_prompt_level'] += sum(r['same_known_prompt_level'] for r in record['name_errors'])
    result = {'scope': 'all already-downloaded selected public text traces; heterogeneous policies/budgets/versions',
              'files': files, 'file_count': len(files), 'totals': dict(totals),
              'all_alignment_checks_passed': all(r['call_result_alignment_ok'] for r in files),
              'causal_or_counterfactual_score_claim': False,
              'limitations': ['Preselected downloads are not a random sample of all games.',
                  'Prompt levels can lag actions inside a Python call; RESET can intervene.',
                  'Syntax does not establish assignment execution or whether a value can be retained.',
                  'No model code was executed and no missing hidden rerun logs were inferred.']}
    from build import write_stable_json
    write_stable_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}, indent=2))


if __name__ == '__main__': main()

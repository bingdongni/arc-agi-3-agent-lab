import json
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timedelta

import pytest

import build
from release import runtime


def test_generated_scoring_source_anchors_deadline_to_notebook_start():
    notebook = json.loads(Path('frozen/base.ipynb').read_text(encoding='utf8'))
    source = ''.join(notebook['cells'][20]['source'])
    transformed = build.transform_run(source)
    assert 'NOTEBOOK_START_EPOCH' in transformed
    assert 'notebook_soft_deadline' in transformed
    assert 'soft_end = None' not in transformed


def test_actual_transformed_scoring_tail_anchors_and_validates_budget():
    notebook = json.loads(Path('frozen/base.ipynb').read_text(encoding='utf8'))
    source = build.transform_run(''.join(notebook['cells'][20]['source']))
    start = source.index('# Reserve teardown time')
    end = source.index('# This await owns both benchmark and watchdog failures.', start)
    tail = source[start:end]
    start_epoch = 1_700_000_000.0
    namespace = {
        'NOTEBOOK_START_EPOCH': start_epoch,
        'target': SimpleNamespace(max_runtime_s=32400.0),
        'notebook_soft_deadline': runtime.notebook_soft_deadline,
    }
    exec(tail, namespace, namespace)
    expected = datetime.fromtimestamp(start_epoch) + timedelta(seconds=32400.0 - 600.0)
    assert namespace['soft_end'] == expected
    for budget in (0.0, float('inf')):
        namespace = {
            'NOTEBOOK_START_EPOCH': start_epoch,
            'target': SimpleNamespace(max_runtime_s=budget),
            'notebook_soft_deadline': runtime.notebook_soft_deadline,
        }
        with pytest.raises(RuntimeError, match='positive finite'):
            exec(tail, namespace, namespace)

import ast
import json

import startup_probe


def test_gateway_recorder_can_attach_after_first_health_request():
    from flask import Flask
    app = Flask(__name__)
    app.add_url_rule('/health', endpoint='health', view_func=lambda: 'ready')
    app.add_url_rule('/api/cmd/RESET', endpoint='reset', view_func=lambda: 'reset')
    client = app.test_client()
    assert client.get('/health').status_code == 200
    events = []
    startup_probe.attach_gateway_recorder(app, lambda kind, **kw: events.append((kind, kw)))
    assert client.get('/api/cmd/RESET').status_code == 200
    assert events == [('gateway_action', {'path': '/api/cmd/RESET', 'status': 200})]


def test_cold_probe_keeps_real_cold_start_and_refuses_formal_submission(tmp_path):
    receipt = startup_probe.build_probe(tmp_path)
    assert receipt['hard_deadline_seconds'] == 3600
    assert receipt['parquet_sink_tested'] is False
    nb = json.loads((tmp_path/startup_probe.NOTEBOOK_NAME).read_text(encoding='utf-8'))
    sources = {c.get('id'):''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'}
    assert 'KAGGLE_IS_COMPETITION_RERUN' in sources['cold-start-bootstrap']
    assert 'forbidden as a competition submission' in sources['cold-start-bootstrap']
    assert not any('_wait_for_full_model' in s for s in sources.values())
    assert 'await bm.run' not in sources['cold-start-run']  # owned by the real watchdog await
    assert 'bm.run(soft_end_time=soft_end, runtime_environment=target, minimal_diagnostics=TRUE_SUBMISSION)' in sources['cold-start-run']
    assert 'validate_submission(WORKING_DIR)' not in sources['cold-start-run']
    for s in sources.values():
        compile(s, '<cold-start-probe>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

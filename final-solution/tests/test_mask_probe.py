import json
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

import pytest

import mask_probe
import launch_mask_probe
from component_evidence_research import novel_mask_shifts
from inference.agent.action_evidence import describe_effect
from inference.utils.grid_utils import ARC_COLOR_CHARS


def test_augmented_effect_is_bounded_to_two_exact_patterns(monkeypatch):
    monkeypatch.setattr(mask_probe,'_BASE_EFFECT',describe_effect,raising=False)
    monkeypatch.setattr(mask_probe,'_NOVEL_MASKS',novel_mask_shifts,raising=False)
    monkeypatch.setattr(mask_probe,'_COLORS',ARC_COLOR_CHARS,raising=False)
    monkeypatch.setattr(mask_probe,'_MASK_COUNTS',{'calls':0,'augmented':0,'correspondences':0},raising=False)
    from test_component_evidence_research import pair
    before,after=pair()
    text,key=mask_probe.augmented_effect(before,after)
    assert 'unique connected patterns' in text and 'shift=(2, 3)' in text
    assert 'identity unresolved' in text
    assert mask_probe._MASK_COUNTS['augmented']==1
    hash(key)  # Hashable is required; zero itself is a valid hash.
    unchanged,_=mask_probe.augmented_effect(before,before)
    assert 'unique connected patterns' not in unchanged


def test_wait_idle_requires_actual_successful_flush():
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.path)
            ok=len(calls)>=3
            self.send_response(200 if ok else 400);self.end_headers()
            self.wfile.write(b'Cache flushed.\n' if ok else b'busy')
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        mask_probe.wait_idle(f'http://127.0.0.1:{server.server_port}',timeout_s=1,interval_s=.01)
        assert calls==['/flush_cache']*3
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)


def test_treatment_records_auxiliary_failures_instead_of_hiding_them(monkeypatch):
    from test_component_evidence_research import pair
    monkeypatch.setattr(mask_probe,'_BASE_EFFECT',describe_effect,raising=False)
    monkeypatch.setattr(mask_probe,'_MASK_COUNTS',{},raising=False)
    def broken(*args):raise ValueError('fixture invalid mask')
    monkeypatch.setattr(mask_probe,'_NOVEL_MASKS',broken,raising=False)
    with pytest.raises(ValueError):mask_probe.augmented_effect(*pair())
    assert mask_probe._MASK_COUNTS['errors']==1


def test_comparison_has_isolation_counterbalance_and_refuses_formal_run(tmp_path):
    receipt=mask_probe.build_probe(tmp_path)
    assert receipt['order']==['control_1','masks_1','masks_2','control_2']
    assert receipt['arm_policy_seconds']==5400 and receipt['hard_deadline_seconds']==27000
    assert receipt['fresh_policy_process_per_arm'] and receipt['idle_cache_flush_before_arm']
    nb=json.loads((tmp_path/mask_probe.NOTEBOOK_NAME).read_text(encoding='utf-8'))
    code='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    assert 'must NEVER be submitted' in code
    assert 'start_new_session=True' in code and 'wait_idle' in code
    assert nb['metadata']['arc3_diagnostic_only'] is True


def test_next_experiment_is_blocked_while_recovery_is_unqualified(tmp_path):
    candidate=tmp_path/'candidates/recovery-20261031';candidate.mkdir(parents=True)
    (candidate/'release-manifest.json').write_text(json.dumps({
        'requires_startup_qualification':True,'startup_qualification':{'status':'pending'}}))
    with pytest.raises(RuntimeError,match='qualification is pending'):
        launch_mask_probe.require_ready(tmp_path)

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import publish
from submission_guard import claim_submission


def test_claims_use_utc_days_and_preserve_version_uniqueness(tmp_path):
    database = tmp_path / 'claims.sqlite'
    first = claim_submission(database, kernel_id='fixture/kernel', version=1,
        notebook_sha256='a'*64, now=datetime(2026, 10, 31, 0, 30,
                                           tzinfo=timezone(timedelta(hours=8))))
    assert first['utc_day'] == '2026-10-30'
    with pytest.raises(RuntimeError, match='already has a submission claim'):
        claim_submission(database, kernel_id='fixture/kernel', version=2,
            notebook_sha256='b'*64, now=datetime(2026, 10, 30, 23, tzinfo=timezone.utc))
    with pytest.raises(RuntimeError, match='already has a submission claim'):
        claim_submission(database, kernel_id='fixture/kernel', version=1,
            notebook_sha256='a'*64, now=datetime(2026, 10, 31, 1, tzinfo=timezone.utc))
    assert claim_submission(database, kernel_id='fixture/kernel', version=2,
        notebook_sha256='b'*64, now=datetime(2026, 10, 31, 1, tzinfo=timezone.utc))


def test_concurrent_publishers_acquire_only_one_daily_claim(tmp_path):
    database = tmp_path / 'claims.sqlite'
    barrier = threading.Barrier(4)

    def attempt(version):
        barrier.wait()
        try:
            claim_submission(database, kernel_id='fixture/kernel', version=version,
                notebook_sha256='a'*64, now=datetime(2026, 10, 31, 1, tzinfo=timezone.utc))
            return 'claimed'
        except RuntimeError:
            return 'blocked'

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(attempt, range(1, 5)))
    assert outcomes.count('claimed') == 1
    assert outcomes.count('blocked') == 3


@pytest.fixture
def release_fixture(tmp_path, monkeypatch):
    dist = tmp_path / 'dist'
    dist.mkdir()
    metadata = {'id': 'fixture/kernel', 'is_private': True, 'enable_internet': False}
    notebook = {'cells': [{'cell_type': 'code', 'source': ['x=1\n']}]}
    (dist / 'release-manifest.json').write_text(json.dumps({'test_execution': {'status': 'passed'}}))
    (dist / 'kernel-metadata.json').write_text(json.dumps(metadata))
    (dist / publish.build.NOTEBOOK_NAME).write_text(json.dumps(notebook))
    monkeypatch.setattr(publish, 'verify_manifest', lambda *args, **kwargs: None)
    monkeypatch.setattr(publish, 'read_allowance', lambda api: 1)
    api = Mock()
    api.kernels_status.return_value = {'status': 'COMPLETE'}
    api.competition_submit_code.return_value = SimpleNamespace(to_dict=lambda: {'ref': 123})

    def pull(reference, *, path, metadata, quiet):
        folder = Path(path)
        (folder / 'remote.ipynb').write_text(json.dumps(notebook))
        (folder / 'kernel-metadata.json').write_text((dist / 'kernel-metadata.json').read_text())

    api.kernels_pull.side_effect = pull
    return tmp_path, dist, api


def test_submission_is_single_request_and_read_only_check_preserves_receipt(release_fixture):
    root, dist, api = release_fixture
    result = publish.publish(api, root=root, version=2, submit=True)
    assert result['state'] == 'submitted'
    verified = publish.publish(api, root=root, version=2)
    assert verified['state'] == 'submitted'
    assert verified['submission_response'] == {'ref': 123}
    assert verified['submission_claim'] == result['submission_claim']
    with pytest.raises(RuntimeError, match='submission claim'):
        publish.publish(api, root=root, version=2, submit=True)
    assert json.loads((dist / 'publication-receipt.json').read_text())['state'] == 'submitted'
    api.competition_submit_code.assert_called_once()
    with sqlite3.connect(root / 'reports/submission-claims.sqlite') as connection:
        assert connection.execute('SELECT state FROM claims').fetchall() == [('accepted',)]


def test_ambiguous_submission_cannot_be_erased_by_read_only_verification(release_fixture):
    root, dist, api = release_fixture
    api.competition_submit_code.side_effect = ConnectionError('ambiguous server acceptance')
    with pytest.raises(ConnectionError):
        publish.publish(api, root=root, version=2, submit=True)
    pending = (dist / 'publication-receipt.json').read_bytes()
    for submit in (False, True):
        with pytest.raises(RuntimeError, match='unresolved outcome'):
            publish.publish(api, root=root, version=2, submit=submit)
    assert (dist / 'publication-receipt.json').read_bytes() == pending
    api.competition_submit_code.assert_called_once()


def test_stale_allowance_does_not_allow_second_version_same_day(release_fixture):
    root, dist, api = release_fixture
    publish.publish(api, root=root, version=2, submit=True)
    prior = (dist / 'publication-receipt.json').read_bytes()
    with pytest.raises(RuntimeError, match='submission claim'):
        publish.publish(api, root=root, version=3, submit=True)
    api.competition_submit_code.assert_called_once()
    assert (dist / 'publication-receipt.json').read_bytes() == prior


def test_read_only_verification_cannot_overwrite_a_concurrent_request(release_fixture):
    root, dist, api = release_fixture
    original_pull = api.kernels_pull.side_effect
    pending = {'state': 'submission_request_started', 'version': 2, 'request_marker': 'concurrent'}

    def concurrent_pull(*args, **kwargs):
        original_pull(*args, **kwargs)
        (dist / 'publication-receipt.json').write_text(json.dumps(pending))

    api.kernels_pull.side_effect = concurrent_pull
    publish.publish(api, root=root, version=2)
    assert json.loads((dist / 'publication-receipt.json').read_text()) == pending
    api.competition_submit_code.assert_not_called()


def test_final_approval_callback_blocks_before_claim_or_request(release_fixture):
    root,dist,api=release_fixture
    def revoked():
        raise RuntimeError('user approval revoked or expired')
    with pytest.raises(RuntimeError,match='revoked'):
        publish.publish(api,root=root,version=2,submit=True,before_submit=revoked)
    assert not (root/'reports/submission-claims.sqlite').exists()
    assert not (dist/'publication-receipt.json').exists()
    api.competition_submit_code.assert_not_called()


def test_explicit_canonical_ledger_is_shared_instead_of_new_worktree_ledger(release_fixture):
    root,dist,api=release_fixture
    database=root/'canonical-original/claims.sqlite'
    result=publish.publish(api,root=root,version=2,submit=True,claim_database=database)
    assert result['state']=='submitted'
    assert database.is_file()
    assert not (root/'reports/submission-claims.sqlite').exists()
    with sqlite3.connect(database) as connection:
        assert connection.execute('SELECT state FROM claims').fetchall()==[('accepted',)]

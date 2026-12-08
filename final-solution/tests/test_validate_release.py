import hashlib
import json

import pandas as pd
import pytest

import validate_release


def _artifacts(tmp_path, rows):
    out = tmp_path / 'submission.parquet'
    if rows:
        frame = pd.DataFrame(rows)
    else:
        frame = pd.DataFrame({
            'row_id': pd.Series([], dtype='string'),
            'game_id': pd.Series([], dtype='string'),
            'end_of_game': pd.Series([], dtype='bool'),
            'score': pd.Series([], dtype='float64'),
        })
    frame.to_parquet(out, index=False)
    nb = tmp_path / 'candidate.ipynb'; nb.write_text(json.dumps({'cells':[{'cell_type':'code','source':['x=1']}], 'metadata': {'arc3_release': {'source_files': {'inference/x.py': hashlib.sha256(b'x').hexdigest()}, 'source_archive_sha256':'a'*64, 'builder_sha256':hashlib.sha256(b'b').hexdigest(), 'runtime_sha256':hashlib.sha256(b'c').hexdigest(), 'test_evidence': {'tests/test_validate_release.py': hashlib.sha256(b'test').hexdigest()}, 'test_command': 'pytest: tests source/tests'}}}), encoding='utf8')
    kernel = tmp_path / 'kernel-metadata.json'; kernel.write_text(json.dumps({'id':'owner/candidate','is_private':True,'dataset_sources':['owner/data'],'model_sources':['owner/model'],'competition_sources':['owner/comp']}), encoding='utf8')
    src = tmp_path / 'source' / 'inference'; src.mkdir(parents=True); (src/'x.py').write_bytes(b'x')
    return out, nb, kernel, src.parent


def test_rejects_exact_commit_placeholder(tmp_path):
    out, *_ = _artifacts(tmp_path, [{'row_id':'1_0','game_id':'1','end_of_game':True,'score':1}])
    with pytest.raises(validate_release.ReleaseValidationError, match='placeholder'):
        validate_release.validate_submission_artifact(out)


def test_allows_valid_zero_score(tmp_path):
    out, *_ = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0.0}])
    assert validate_release.validate_submission_artifact(out)['rows'] == 1


def test_rejects_zero_row_parquet(tmp_path):
    out, *_ = _artifacts(tmp_path, [])
    with pytest.raises(validate_release.ReleaseValidationError, match='empty'):
        validate_release.validate_submission_artifact(out)


def test_placeholder_with_null_score_is_validation_error(tmp_path):
    out, *_ = _artifacts(tmp_path, [{'row_id':'1_0','game_id':'1','end_of_game':True,'score':None}])
    with pytest.raises(validate_release.ReleaseValidationError):
        validate_release.validate_submission_artifact(out)


@pytest.mark.parametrize('kind', ['missing','empty'])
def test_rejects_missing_or_empty_output(tmp_path, kind):
    out, *_ = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0}])
    if kind == 'missing': out.unlink()
    else: out.write_bytes(b'')
    with pytest.raises(validate_release.ReleaseValidationError): validate_release.validate_submission_artifact(out)


def test_manifest_binds_source_and_detects_missing_member(tmp_path):
    out, nb, kernel, src = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0}])
    report = validate_release.validate_release(nb, kernel, out, source_root=src)
    manifest = validate_release.write_manifest(tmp_path/'manifest.json', report, builder_hash=hashlib.sha256(b'b').hexdigest(), runtime_hash=hashlib.sha256(b'c').hexdigest(), tests=['tests/test_validate_release.py'])
    data = json.loads(manifest.read_text())
    assert data['notebook_sha256'] == hashlib.sha256(nb.read_bytes()).hexdigest()
    assert data['submission_sha256'] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert data['submission_bytes'] == out.stat().st_size
    (src/'inference'/'x.py').unlink()
    with pytest.raises(validate_release.ReleaseValidationError, match='source member'):
        validate_release.validate_release(nb, kernel, out, source_root=src)


def test_manifest_mismatch_is_rejected(tmp_path):
    out, nb, kernel, src = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0}])
    report = validate_release.validate_release(nb, kernel, out, source_root=src)
    manifest = validate_release.write_manifest(tmp_path/'manifest.json', report, builder_hash=hashlib.sha256(b'b').hexdigest(), runtime_hash=hashlib.sha256(b'c').hexdigest(), tests=['tests/test_validate_release.py'])
    builder = tmp_path / 'build.py'; builder.write_bytes(b'b')
    runtime = tmp_path / 'runtime.py'; runtime.write_bytes(b'c')
    test_root = tmp_path / 'test-root'; (test_root / 'tests').mkdir(parents=True); (test_root / 'tests' / 'test_validate_release.py').write_bytes(b'test')
    nb.write_text(nb.read_text()+'\n', encoding='utf8')
    with pytest.raises(validate_release.ReleaseValidationError, match='manifest mismatch'):
        validate_release.verify_manifest(manifest, nb, kernel, out, source_root=src, builder_path=builder, runtime_path=runtime, test_root=test_root)


def test_manifest_submission_mismatch_is_rejected(tmp_path):
    out, nb, kernel, src = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0}])
    report = validate_release.validate_release(nb, kernel, out, source_root=src)
    manifest = validate_release.write_manifest(tmp_path/'manifest.json', report, builder_hash=hashlib.sha256(b'b').hexdigest(), runtime_hash=hashlib.sha256(b'c').hexdigest(), tests=['tests/test_validate_release.py'])
    builder = tmp_path / 'build.py'; builder.write_bytes(b'b')
    runtime = tmp_path / 'runtime.py'; runtime.write_bytes(b'c')
    test_root = tmp_path / 'test-root'; (test_root / 'tests').mkdir(parents=True); (test_root / 'tests' / 'test_validate_release.py').write_bytes(b'test')
    out.write_bytes(out.read_bytes() + b'\n')
    with pytest.raises(validate_release.ReleaseValidationError, match='submission'):
        validate_release.verify_manifest(manifest, nb, kernel, out, source_root=src, builder_path=builder, runtime_path=runtime, test_root=test_root)


def test_nested_kernel_credential_key_is_rejected(tmp_path):
    out, nb, kernel, src = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0}])
    value = json.loads(kernel.read_text())
    value['metadata'] = {'api_key': 'should-not-be-here'}
    kernel.write_text(json.dumps(value), encoding='utf8')
    with pytest.raises(validate_release.ReleaseValidationError, match='credential'):
        validate_release.validate_release(nb, kernel, out, source_root=src)


def test_nested_notebook_credential_key_is_rejected(tmp_path):
    out, nb, kernel, src = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0}])
    value = json.loads(nb.read_text())
    value['metadata']['provider'] = {'auth': {'secret': 'should-not-be-here'}}
    nb.write_text(json.dumps(value), encoding='utf8')
    with pytest.raises(validate_release.ReleaseValidationError, match='credential'):
        validate_release.validate_release(nb, kernel, out, source_root=src)


def test_report_carries_builder_and_runtime_bindings(tmp_path):
    out, nb, kernel, src = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0}])
    report = validate_release.validate_release(nb, kernel, out, source_root=src)
    assert report['builder_sha256'] == hashlib.sha256(b'b').hexdigest()
    assert report['runtime_sha256'] == hashlib.sha256(b'c').hexdigest()
    assert report['test_evidence']['tests/test_validate_release.py'] == hashlib.sha256(b'test').hexdigest()


def test_verify_manifest_checks_source_builder_runtime_and_tests(tmp_path):
    out, nb, kernel, src = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0}])
    builder = tmp_path / 'build.py'; builder.write_bytes(b'b')
    runtime = tmp_path / 'runtime.py'; runtime.write_bytes(b'c')
    report = validate_release.validate_release(nb, kernel, out, source_root=src)
    manifest = validate_release.write_manifest(
        tmp_path/'manifest.json', report,
        builder_hash=hashlib.sha256(builder.read_bytes()).hexdigest(),
        runtime_hash=hashlib.sha256(runtime.read_bytes()).hexdigest(),
        tests=['tests/test_validate_release.py'],
    )
    test_root = tmp_path / 'test-root'; (test_root / 'tests').mkdir(parents=True)
    (test_root / 'tests' / 'test_validate_release.py').write_bytes(b'test')
    validate_release.verify_manifest(manifest, nb, kernel, out, source_root=src, builder_path=builder, runtime_path=runtime, test_root=test_root)
    with pytest.raises(validate_release.ReleaseValidationError, match='paths'):
        validate_release.verify_manifest(manifest, nb, kernel, out)
    builder.write_bytes(b'changed')
    with pytest.raises(validate_release.ReleaseValidationError, match='builder'):
        validate_release.verify_manifest(manifest, nb, kernel, out, source_root=src, builder_path=builder, runtime_path=runtime, test_root=test_root)
    builder.write_bytes(b'b')
    runtime.write_bytes(b'changed runtime')
    with pytest.raises(validate_release.ReleaseValidationError, match='runtime'):
        validate_release.verify_manifest(manifest, nb, kernel, out, source_root=src, builder_path=builder, runtime_path=runtime, test_root=test_root)
    runtime.write_bytes(b'c')
    source_file = src / 'inference' / 'x.py'
    source_file.write_bytes(b'changed source')
    with pytest.raises(validate_release.ReleaseValidationError, match='source member'):
        validate_release.verify_manifest(manifest, nb, kernel, out, source_root=src, builder_path=builder, runtime_path=runtime, test_root=test_root)
    source_file.write_bytes(b'x')
    (test_root / 'tests' / 'test_validate_release.py').write_bytes(b'changed test')
    with pytest.raises(validate_release.ReleaseValidationError, match='test evidence'):
        validate_release.verify_manifest(manifest, nb, kernel, out, source_root=src, builder_path=builder, runtime_path=runtime, test_root=test_root)


def test_verify_release_manifest_requires_test_evidence(tmp_path):
    out, nb, kernel, src = _artifacts(tmp_path, [{'row_id':'g_0','game_id':'g','end_of_game':True,'score':0}])
    report = validate_release.validate_release(nb, kernel, out, source_root=src)
    manifest = validate_release.write_manifest(tmp_path/'manifest.json', report, builder_hash=hashlib.sha256(b'b').hexdigest(), runtime_hash=hashlib.sha256(b'c').hexdigest(), tests=['tests/test_validate_release.py'])
    data = json.loads(manifest.read_text())
    data['tests'] = []
    manifest.write_text(json.dumps(data), encoding='utf8')
    with pytest.raises(validate_release.ReleaseValidationError, match='tests'):
        validate_release.verify_manifest(manifest, nb, kernel, out)

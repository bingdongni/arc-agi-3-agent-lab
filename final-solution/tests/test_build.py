import ast
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import build
from release import runtime


ROOT = Path(__file__).resolve().parents[1]


class ArchiveTests(unittest.TestCase):
    def test_archive_is_deterministic_and_verifies_each_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'inference').mkdir()
            source = root / 'inference' / 'sample.py'
            source.write_bytes(b'value = 42\n')
            bundle = build.source_archive(root)
            self.assertEqual(bundle, build.source_archive(root))
            self.assertEqual(bundle['files'], {'inference/sample.py': hashlib.sha256(b'value = 42\n').hexdigest()})
            target = root / 'installed'
            runtime.install_source_archive(bundle, target)
            self.assertEqual((target / 'inference' / 'sample.py').read_bytes(), b'value = 42\n')

    def test_altered_archive_bytes_fail_before_install(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'inference').mkdir()
            (root / 'inference' / 'sample.py').write_bytes(b'value = 42\n')
            bundle = build.source_archive(root)
            bundle['archive_b85'] = ('0' if bundle['archive_b85'][0] != '0' else '1') + bundle['archive_b85'][1:]
            with self.assertRaisesRegex(RuntimeError, 'archive.*hash'):
                runtime.install_source_archive(bundle, root / 'installed')
            self.assertFalse((root / 'installed').exists())

    def test_source_manifest_tampering_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'inference').mkdir()
            (root / 'inference' / 'sample.py').write_bytes(b'value = 42\n')
            bundle = build.source_archive(root)
            bundle['files']['inference/sample.py'] = '0' * 64
            with self.assertRaisesRegex(RuntimeError, 'source.*hash'):
                runtime.install_source_archive(bundle, root / 'installed')


class NotebookTests(unittest.TestCase):
    def test_new_kernel_title_resolves_to_the_requested_id(self):
        with tempfile.TemporaryDirectory() as directory:
            build.build_candidate(output_dir=directory, kernel_id='fixture/recovery-20261031')
            metadata = json.loads((Path(directory)/'kernel-metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['title'], 'recovery-20261031')
            self.assertEqual(metadata['id'], 'fixture/recovery-20261031')

    def test_feature_switch_controls_actual_setup_dictionary(self):
        notebook = json.loads((ROOT / 'frozen' / 'base.ipynb').read_text(encoding='utf-8'))
        source = ''.join(notebook['cells'][4]['source'])
        for enabled in (False, True):
            transformed = build.transform_setup(source, action_evidence=enabled)
            tree = ast.parse(transformed)
            node = next(node for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == 'setup_env' for target in node.targets))
            namespace = {'SERVER_BASE_URL': 'http://fixture/v1', 'SERVED_MODEL_NAME': 'fixture',
                         'SERVED_MODEL_HOST': 'fixture', 'SERVED_MODEL_PORT': 8001}
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<actual-setup-env>', 'exec'), namespace)
            self.assertEqual(namespace['setup_env']['ARC3_ANALYZER_HEALTH_URL'], 'http://fixture:8001/health')
            self.assertEqual(namespace['setup_env']['ARC3_ACTION_EVIDENCE'], '1' if enabled else '0')
            self.assertEqual(namespace['setup_env']['ARC3_MODEL_CHECKS'], '0')

    def test_build_refreshes_source_and_preserves_attribution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / 'frozen', root / 'frozen')
            (root / 'release').mkdir()
            shutil.copyfile(ROOT / 'release' / 'runtime.py', root / 'release' / 'runtime.py')
            (root / 'source' / 'inference').mkdir(parents=True)
            shutil.copytree(ROOT / 'source' / 'tests', root / 'source' / 'tests')
            shutil.copytree(ROOT / 'tests', root / 'tests')
            shutil.copyfile(ROOT / 'pytest.ini', root / 'pytest.ini')
            module = root / 'source' / 'inference' / 'episode_notebook.py'
            module.write_bytes(b'version = 1\n')
            (root / 'source' / 'LICENSE').write_bytes(b'Apache License 2.0\n')
            (root / 'source' / 'NOTICE').write_bytes(b'Attribution\n')
            first = build.build_candidate(root)
            module.write_bytes(b'version = 2\n')
            second = build.build_candidate(root)
            self.assertNotEqual(first['notebook_sha256'], second['notebook_sha256'])
            self.assertEqual(second['source_files']['inference/episode_notebook.py'], hashlib.sha256(b'version = 2\n').hexdigest())
            self.assertIn('LICENSE', second['source_files'])
            self.assertIn('NOTICE', second['source_files'])

    def test_build_is_deterministic_and_cells_are_native_python(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            pd.DataFrame([['1_0', '1', True, 1]], columns=['row_id', 'game_id', 'end_of_game', 'score']).to_parquet(output / 'submission.parquet', index=False)
            report = build.build_candidate(ROOT, output)
            first = {p.name: p.read_bytes() for p in output.iterdir()}
            self.assertEqual(report, build.build_candidate(ROOT, output))
            self.assertEqual(first, {p.name: p.read_bytes() for p in output.iterdir()})
            notebook = json.loads((output / 'arc3-final-20261030.ipynb').read_text(encoding='utf-8'))
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    compile(''.join(cell['source']), '<generated-cell>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            kernel = json.loads((output / 'kernel-metadata.json').read_text(encoding='utf-8'))
            original = json.loads((ROOT / 'frozen' / 'base-kernel.json').read_text(encoding='utf-8'))
            for key in ['dataset_sources', 'model_sources', 'competition_sources', 'docker_image', 'machine_shape']:
                self.assertEqual(kernel[key], original[key])
            self.assertEqual(kernel['id'], 'bingdongni/arc3-final-20261030')
            self.assertEqual(report['notebook_sha256'], hashlib.sha256(first['arc3-final-20261030.ipynb']).hexdigest())
            self.assertTrue(report['tests'])
            self.assertIn('python -X utf8 -m pytest -c pytest.ini tests source/tests -q', report['tests'])
            self.assertEqual(report['test_evidence']['pytest.ini'], hashlib.sha256((ROOT / 'pytest.ini').read_bytes()).hexdigest())
            manifest = json.loads((output / 'release-manifest.json').read_text(encoding='utf8'))
            self.assertEqual(manifest['tests'], report['tests'])
            self.assertEqual(manifest['test_evidence'], report['test_evidence'])
            self.assertEqual(manifest['test_execution']['status'], 'not_run')
            self.assertIsNone(manifest['submission_sha256'])
            self.assertEqual(manifest['submission_binding']['status'], 'not_scored')
            self.assertEqual(report['test_evidence']['tests/test_build.py'], hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def test_test_evidence_hash_changes_when_listed_test_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / 'frozen', root / 'frozen')
            shutil.copytree(ROOT / 'release', root / 'release')
            shutil.copytree(ROOT / 'source', root / 'source')
            shutil.copytree(ROOT / 'tests', root / 'tests')
            shutil.copyfile(ROOT / 'pytest.ini', root / 'pytest.ini')
            target_test = root / 'tests' / 'test_build.py'
            target_test.write_bytes(b'assert True\n')
            before = build.build_candidate(root)
            before_manifest = json.loads((root / 'dist' / 'release-manifest.json').read_text(encoding='utf8'))
            target_test.write_bytes(b'assert False\n')
            after = build.build_candidate(root)
            self.assertNotEqual(before['test_evidence']['tests/test_build.py'], after['test_evidence']['tests/test_build.py'])
            after_manifest = json.loads((root / 'dist' / 'release-manifest.json').read_text(encoding='utf8'))
            self.assertNotEqual(before_manifest['test_evidence']['tests/test_build.py'], after_manifest['test_evidence']['tests/test_build.py'])


class ModeCellTests(unittest.IsolatedAsyncioTestCase):
    async def test_unresolved_gateway_does_not_touch_external_output(self):
        with tempfile.TemporaryDirectory() as directory:
            stale = Path(directory) / 'submission.parquet'
            stale.write_bytes(b'old placeholder')
            namespace = dict(vars(runtime))
            placeholders = []
            namespace['write_commit_placeholder'] = lambda path: placeholders.append(path)
            env = {'ARC_BASE_URL': 'http://missing.invalid/', 'ARC3_WORKING_DIR': directory, 'ARC3_GATEWAY_TIMEOUT_SECONDS': '0'}
            with patch.dict('os.environ', env, clear=True), patch.object(runtime.socket, 'getaddrinfo', side_effect=runtime.socket.gaierror('unresolved')):
                with self.assertRaisesRegex(RuntimeError, 'gateway.*ready'):
                    await runtime.execute_cells([build.MODE_SOURCE], namespace)
            self.assertEqual(stale.read_bytes(), b'old placeholder')
            self.assertEqual(placeholders, [])


if __name__ == '__main__':
    unittest.main()

"""Read-only differential replay of already-local public observation archives.

Streams frame blobs, verifies their original hashes, and compares the COMPLETE
segmentation object to the frozen 27.20 source. Timings are CPU process time,
not a prediction of end-to-end GPU throughput or a counterfactual game score.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source'))
from inference.evidence_memory import decode_frame
from inference.utils.grid_utils import ARC_COLOR_CHARS
from inference.utils.segmentation import segment_layer

REFERENCE = ROOT / 'tests/fixtures/segmentation_reference.py'
REFERENCE_HASH = '0d19669e5a36351e41a6b94b7c68f5b258829de78441a03a8749687c262b452c'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def audit_session(task):
    path, expected, limit = task
    path = Path(path)
    if sha(path) != expected or sha(REFERENCE) != REFERENCE_HASH:
        raise RuntimeError('archive/reference hash mismatch: ' + path.name)
    spec = importlib.util.spec_from_file_location('frozen_segmentation', REFERENCE)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    rows = []
    old_total = new_total = 0.0
    output_hash = hashlib.sha256()
    # SQLite read-only URI; no sidecar or database writes are allowed.
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as connection:
        count = connection.execute('SELECT COUNT(*) FROM frames').fetchone()[0]
        query = 'SELECT hash,width,height,payload FROM frames ORDER BY hash'
        if limit is not None:
            query += ' LIMIT ' + str(int(limit))
        for index, (digest, width, height, payload) in enumerate(connection.execute(query)):
            grid = decode_frame(payload, width=width, height=height, expected_hash=digest)
            # Alternate evaluation order to reduce a fixed-order warm-cache bias.
            if index % 2:
                started = time.process_time()
                new = segment_layer(grid, ARC_COLOR_CHARS)
                new_time = time.process_time() - started
                started = time.process_time()
                old = reference.segment_layer(grid, ARC_COLOR_CHARS)
                old_time = time.process_time() - started
            else:
                started = time.process_time()
                old = reference.segment_layer(grid, ARC_COLOR_CHARS)
                old_time = time.process_time() - started
                started = time.process_time()
                new = segment_layer(grid, ARC_COLOR_CHARS)
                new_time = time.process_time() - started
            if old != new:
                raise RuntimeError('complete segmentation mismatch: ' + path.name + '/' + digest)
            old_total += old_time
            new_total += new_time
            output_hash.update(digest.encode('ascii'))
            output_hash.update(json.dumps(new, separators=(',', ':')).encode('utf-8'))
            rows.append({'frame_sha256': digest, 'components': len(new['nodes']),
                         'old_cpu_seconds': old_time, 'new_cpu_seconds': new_time})
    if sha(path) != expected:
        raise RuntimeError('archive changed during read: ' + path.name)
    return {'file': path.name, 'sha256': expected, 'available_frames': count,
            'checked_frames': len(rows), 'mismatches': 0, 'output_sha256': output_hash.hexdigest(),
            'old_cpu_seconds': old_total, 'new_cpu_seconds': new_total,
            'component_min': min((r['components'] for r in rows), default=None),
            'component_max': max((r['components'] for r in rows), default=None),
            'frames': rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--archive-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-session', type=int)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or (args.per_session is not None and args.per_session < 1):
        raise RuntimeError('output must be new; sample size must be positive')
    source = ROOT / 'source/inference/utils/segmentation.py'
    source_hash = sha(source)
    audit = json.loads(args.archive_audit.read_text(encoding='utf-8'))
    tasks = [(str(args.archive / s['file']), s['sha256'], args.per_session)
             for s in audit['sessions']]
    if len(tasks) != 100 or len({p for p, _, _ in tasks}) != 100:
        raise RuntimeError('expected the exact previously audited 100-session archive')
    started = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 4))) as pool:
        futures = [pool.submit(audit_session, task) for task in tasks]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 10 == 0:
                print(json.dumps({'sessions_finished': len(results), 'of': len(tasks),
                                  'elapsed_seconds': time.monotonic() - started}), flush=True)
    if sha(source) != source_hash:
        raise RuntimeError('candidate segmentation changed during audit')
    results.sort(key=lambda r: r['file'])
    old = sum(r['old_cpu_seconds'] for r in results)
    new = sum(r['new_cpu_seconds'] for r in results)
    report = {'kind': 'exact_output_equivalence_and_local_CPU_timing_not_policy_score',
              'state': 'PASS', 'candidate_sha256': source_hash,
              'reference_sha256': REFERENCE_HASH, 'archive_audit_sha256': sha(args.archive_audit),
              'auditor_sha256': sha(__file__), 'per_session_limit': args.per_session,
              'sessions': results, 'total_frames': sum(r['checked_frames'] for r in results),
              'available_frames': sum(r['available_frames'] for r in results),
              'mismatches': 0, 'old_cpu_seconds': old, 'new_cpu_seconds': new,
              'aggregate_cpu_speedup': old / new, 'elapsed_seconds': time.monotonic() - started,
              'limitations': ['historical public observations, not unseen private games',
                              'CPU timing is not total solver/GPU acceleration or score uplift',
                              'wall-clock scheduling can change policy trajectories despite equal outputs']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != 'sessions'}), flush=True)


if __name__ == '__main__':
    main()

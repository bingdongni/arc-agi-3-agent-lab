"""Small, dependency-free launch contract embedded into the release notebook."""
from __future__ import annotations

import ast
import asyncio
import base64
import bz2
import hashlib
import inspect
import io
import json
import socket
import tarfile
import time
import math
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from urllib.request import urlopen

# Captured in the first executable cell, before gateway waits or source setup.
ARC3_NOTEBOOK_START_EPOCH = time.time()


def runtime_clock_snapshot():
    """Record boot/PID-1 age without assuming either is Kaggle's hard clock."""
    import os
    snapshot = {'notebook_start_epoch': ARC3_NOTEBOOK_START_EPOCH,
                'recorded_at_epoch': time.time(), 'pid': os.getpid()}
    try:
        uptime = float(Path('/proc/uptime').read_text().split()[0])
        stat = Path('/proc/1/stat').read_text()
        start_ticks = float(stat[stat.rfind(')') + 2:].split()[19])
        age = uptime - start_ticks / os.sysconf('SC_CLK_TCK')
        if math.isfinite(uptime) and math.isfinite(age) and uptime >= age >= 0:
            snapshot.update(boot_uptime_seconds=uptime, pid1_age_seconds=age)
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    return snapshot


class RunMode(str, Enum):
    COMMIT = 'commit'
    DIAGNOSTIC = 'diagnostic'
    SCORING = 'scoring'


class GatewayState(str, Enum):
    ABSENT = 'absent'
    READY = 'ready'
    UNREADY = 'unready'


def detect_mode(env, gateway_state):
    """Batch is ordinary execution; only an explicit flag or live gateway scores."""
    requested = env.get('ARC3_RUN_MODE', '').strip().lower()
    if requested and requested not in {mode.value for mode in RunMode}:
        raise ValueError(f'Unknown ARC3_RUN_MODE: {requested!r}')
    state = GatewayState(gateway_state)
    if state is GatewayState.UNREADY:
        raise RuntimeError('Competition gateway is present but not ready; refusing a placeholder')
    if (env.get('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower() in {'1', 'true'}
            or requested == RunMode.SCORING.value or state is GatewayState.READY):
        return RunMode.SCORING
    return RunMode.DIAGNOSTIC if requested == 'diagnostic' else RunMode.COMMIT


def probe_gateway(base_url, timeout_s=2.0):
    """Probe the official read-only games endpoint without opening a scorecard."""
    parsed = urlparse(base_url)
    if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
        raise ValueError('Gateway URL must be an absolute HTTP(S) URL')
    try:
        socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80))
    except socket.gaierror:
        return GatewayState.ABSENT
    try:
        with urlopen(base_url.rstrip('/') + '/api/games', timeout=timeout_s) as response:
            if response.status == 200:
                json.loads(response.read())
                return GatewayState.READY
    except (OSError, ValueError):
        pass
    return GatewayState.UNREADY


async def wait_for_gateway(base_url, timeout_s=600.0, interval_s=5.0):
    deadline = time.monotonic() + timeout_s
    while True:
        state = await asyncio.to_thread(probe_gateway, base_url)
        if state is GatewayState.READY:
            return state
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Competition gateway did not become ready within {timeout_s}s ({state.value})')
        await asyncio.sleep(min(interval_s, max(0, deadline - time.monotonic())))


async def execute_cells(sources, namespace):
    """Run native Python sequentially, awaiting top-level-await code objects."""
    for index, source in enumerate(sources):
        code = compile(source, f'<arc3-cell-{index}>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True)
        result = eval(code, namespace, namespace)
        if inspect.isawaitable(result):
            await result


def prepare_scoring(benchmark, live_games, working_dir):
    # The external gateway owns the real file, including its creation/finalize
    # timing. Never unlink a file that its writer may already have open.
    games = list(live_games)
    if not games:
        raise RuntimeError('Competition Arcade exposed zero live environments')
    benchmark.games = games
    benchmark.n_passes = 1
    benchmark.game_weights = None
    return {'games': len(games), 'passes': 1}


def observe_gateway_output(working_dir):
    """Diagnostic only. File visibility is not the sidecar's finalize contract."""
    result = {'owner': 'Kaggle gateway', 'validated_in_notebook': False}
    try:
        path = Path(working_dir) / 'submission.parquet'
        result['visible_in_notebook'] = path.is_file()
        if result['visible_in_notebook']:
            result['observed_bytes'] = path.stat().st_size
    except OSError as exc:
        result['inspection_error'] = type(exc).__name__
    print(f'Gateway output observation: {result}', flush=True)
    return result


def validate_submission(working_dir):
    """Validate a finalized downloaded artifact, outside the scoring notebook."""
    path = Path(working_dir) / 'submission.parquet'
    if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
        raise RuntimeError(f'Live run must produce a nonempty submission file: {path}')
    try:
        import math
        import pyarrow as pa
        import pyarrow.parquet as pq
        table = pq.read_table(path)
        required = {'row_id', 'game_id', 'end_of_game', 'score'}
        missing = sorted(required - set(table.column_names))
        if missing:
            raise RuntimeError(f'Live submission missing required columns: {missing}')
        if not (pa.types.is_string(table.schema.field('row_id').type) or pa.types.is_large_string(table.schema.field('row_id').type)):
            raise RuntimeError('Live submission row_id must be string')
        if not (pa.types.is_string(table.schema.field('game_id').type) or pa.types.is_large_string(table.schema.field('game_id').type)):
            raise RuntimeError('Live submission game_id must be string')
        if not pa.types.is_boolean(table.schema.field('end_of_game').type):
            raise RuntimeError('Live submission end_of_game must be boolean')
        if not (pa.types.is_integer(table.schema.field('score').type) or pa.types.is_floating(table.schema.field('score').type)):
            raise RuntimeError('Live submission score must be numeric')
        rows = table.select(['row_id', 'game_id', 'end_of_game', 'score']).to_pylist()
        if not rows:
            raise RuntimeError('Live submission parquet is empty: zero rows')
        if len(rows) == 1:
            row = rows[0]
            try:
                is_placeholder_score = float(row.get('score')) == 1.0
            except (TypeError, ValueError, OverflowError):
                is_placeholder_score = False
            if (str(row.get('row_id')) == '1_0' and str(row.get('game_id')) == '1'
                    and row.get('end_of_game') is True and is_placeholder_score):
                raise RuntimeError('Live submission is the known ordinary-commit placeholder')
        if any(row.get('score') is None or not math.isfinite(float(row['score'])) for row in rows):
            raise RuntimeError('Live submission scores must be finite numbers')
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f'Live submission parquet is unreadable: {path}') from exc
    return path


def validate_benchmark_progress(benchmark):
    """Catch swallowed setup/solver failures without requiring a positive score.

    TAAF deliberately catches solver exceptions during teardown. A schema-valid
    all-zero parquet alone therefore cannot establish that a policy ever ran.
    """
    runs = list(getattr(benchmark, 'game_runs', ()) or ())
    expected = len(benchmark.games) * int(benchmark.n_passes)
    if not runs or len(runs) != expected:
        raise RuntimeError(f'Benchmark produced {len(runs)} game runs; expected {expected}')
    states = {}
    actions = 0
    notes = []
    for run in runs:
        state = str(getattr(run, 'state', 'unknown'))
        states[state] = states.get(state, 0) + 1
        for action in getattr(run, 'history', ()) or ():
            action_input = getattr(action, 'action', action)
            identity = getattr(action_input, 'id', None)
            name = str(getattr(identity, 'name', identity) or '').upper()
            if name and name not in {'RESET', '0', 'GAMEACTION.RESET'}:
                actions += 1
        note = str(getattr(run, 'solver_note', '') or '')
        if note and note not in notes and len(notes) < 3:
            notes.append(note[:300])
    if actions == 0:
        raise RuntimeError(f'Benchmark executed zero non-RESET actions; states={states}; notes={notes}')
    summary = {'games': len(runs), 'states': states, 'non_reset_actions': actions}
    print(f'Benchmark progress verified: {summary}', flush=True)
    return summary


def notebook_soft_deadline(notebook_start_epoch, target):
    """Reserve teardown time from the notebook-start anchored global budget."""
    budget = float(getattr(target, 'max_runtime_s', 0.0) or 0.0)
    if not math.isfinite(budget) or budget <= 0.0:
        raise RuntimeError(f'Expected a positive finite target max_runtime_s, got {budget!r}.')
    return datetime.fromtimestamp(notebook_start_epoch) + timedelta(
        seconds=budget - min(600.0, budget / 2.0)
    )


def write_commit_placeholder(working_dir):
    import pandas as pd
    directory = Path(working_dir)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([['1_0', '1', True, 1]], columns=['row_id', 'game_id', 'end_of_game', 'score']).to_parquet(directory / 'submission.parquet', index=False)


def server_healthy(url, timeout_s=2.0):
    try:
        with urlopen(url, timeout=timeout_s) as response:
            return response.status == 200
    except OSError:
        return False


async def run_with_server_watchdog(run, process, healthcheck, *, startup_timeout_s=7200.0, check_interval_s=3.0):
    """Release Benchmark now so its existing warmup RESET can preserve liveness.

    A concurrent watchdog enforces startup readiness and process survival. Its
    exceptions cancel the benchmark and propagate through this awaited function.
    No extra game or scorecard is opened here.
    """
    healthy = False
    started = time.monotonic()

    async def watch():
        nonlocal healthy
        while True:
            status = process.poll()
            if status is not None:
                raise RuntimeError(f'Inference server process exited with status {status}')
            if not healthy:
                healthy = bool(await asyncio.to_thread(healthcheck))
                if healthy:
                    print('Inference server is healthy; Benchmark warmup used the normal game path', flush=True)
                elif time.monotonic() - started >= startup_timeout_s:
                    raise RuntimeError(f'Inference server did not become healthy within {startup_timeout_s}s')
            await asyncio.sleep(check_interval_s)

    benchmark_task = asyncio.ensure_future(run)
    watch_task = asyncio.create_task(watch())
    try:
        done, _ = await asyncio.wait({benchmark_task, watch_task}, return_when=asyncio.FIRST_COMPLETED)
        if watch_task in done:
            await watch_task
        result = await benchmark_task
        status = process.poll()
        if status is not None:
            raise RuntimeError(f'Inference server process exited with status {status}')
        if not healthy and not await asyncio.to_thread(healthcheck):
            raise RuntimeError('Benchmark completed before inference server became healthy')
        return result
    finally:
        for task in (benchmark_task, watch_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(benchmark_task, watch_task, return_exceptions=True)


def install_source_archive(bundle, target):
    """Verify the compressed archive and every allowed member before writing."""
    try:
        compressed = base64.b85decode(bundle['archive_b85'])
    except (ValueError, TypeError) as exc:
        raise RuntimeError('Embedded archive hash verification failed') from exc
    if hashlib.sha256(compressed).hexdigest() != bundle['archive_sha256']:
        raise RuntimeError('Embedded archive hash mismatch')
    try:
        archive = tarfile.open(fileobj=io.BytesIO(bz2.decompress(compressed)), mode='r:')
    except (OSError, tarfile.TarError) as exc:
        raise RuntimeError('Invalid embedded source archive') from exc
    files = {}
    with archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if (not member.isfile() or name.is_absolute() or '..' in name.parts
                    or '\\' in member.name or ':' in member.name or str(name) != member.name
                    or member.name in files or member.name not in bundle['files']):
                raise RuntimeError(f'Unexpected source archive member: {member.name}')
            stream = archive.extractfile(member)
            payload = stream.read()
            if hashlib.sha256(payload).hexdigest() != bundle['files'][member.name]:
                raise RuntimeError(f'Embedded source file hash mismatch: {member.name}')
            files[member.name] = payload
    if set(files) != set(bundle['files']) or not files:
        raise RuntimeError('Embedded source manifest is incomplete')
    target = Path(target)
    if target.exists():
        raise RuntimeError(f'Source install requires a fresh target: {target}')
    target.mkdir(parents=True)
    for name, payload in files.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

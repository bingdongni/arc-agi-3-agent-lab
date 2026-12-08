"""Read-only final-window GPU gate. Never launches or submits anything.

The reserve is a planning floor, not a claim about platform queue availability
or whether Kaggle bills a hidden rerun. Raw quota uses integer nanoseconds.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import build
import publish

RESEARCH_REFERENCE = 'bingdongni/arc3-data-workspace-research-20261101/1'
FINAL_RESERVE_SECONDS = 10 * 3600
COLD_SESSION_SECONDS = 5400
DEADLINE = datetime(2026, 11, 2, 23, 59, tzinfo=timezone.utc)


def duration_ns(value):
    if not isinstance(value, dict):
        raise ValueError('Missing raw quota duration')
    def integer(v):
        if type(v) is int:
            return v
        if isinstance(v, str) and re.fullmatch(r'0|[1-9][0-9]*', v):
            return int(v)
        raise ValueError('Quota duration must contain nonnegative integral values')
    seconds = integer(value.get('seconds', 0))
    nanos = integer(value.get('nanos', 0))
    if seconds < 0 or not 0 <= nanos < 1_000_000_000:
        raise ValueError('Invalid raw quota duration')
    return seconds * 1_000_000_000 + nanos


def evaluate(raw, *, purpose, research_status, now=None):
    now = now or datetime.now(timezone.utc)
    if purpose not in {'startup', 'publication'}:
        raise ValueError('Only final startup validation and production publication are budgeted')
    if now.tzinfo is None or now >= DEADLINE:
        raise RuntimeError('Competition deadline reached or time is not timezone-aware')
    # timeReserved can be zero during a running session. A zero reservation
    # alone is not evidence that the already accepted research GPU has stopped.
    if research_status != 'COMPLETE':
        raise RuntimeError('Research must finish and be audited before another GPU session')
    quota = raw['gpuQuota']
    allowed, used, reserved = (duration_ns(quota[k]) for k in
                              ('totalTimeAllowed', 'timeUsed', 'timeReserved'))
    if allowed <= 0 or used + reserved > allowed:
        raise ValueError('Inconsistent raw GPU quota')
    if reserved:
        raise RuntimeError('Another GPU reservation exists; reconcile it first')
    available = allowed - used - reserved
    required_seconds = FINAL_RESERVE_SECONDS + (COLD_SESSION_SECONDS if purpose == 'startup' else 0)
    if available < required_seconds * 1_000_000_000:
        raise RuntimeError(f'Need at least {required_seconds / 3600:g} raw GPU hours for {purpose}')
    return {'checked_at_utc': now.isoformat(), 'purpose': purpose,
            'research_reference': RESEARCH_REFERENCE, 'research_status': research_status,
            'raw_gpu_quota': quota, 'available_gpu_hours': available / 3_600_000_000_000,
            'required_gpu_hours': required_seconds / 3600,
            'final_reserve_hours': FINAL_RESERVE_SECONDS / 3600,
            'startup_session_cap_seconds': COLD_SESSION_SECONDS,
            'scope': 'resource_gate_only_not_qualification_or_submission_approval',
            'assumptions': ['No other account GPU session is launched during this plan.',
                '10h floor budgets 9h evaluation plus 1h publication margin conservatively; '
                'it does not assert hidden reruns consume weekly quota.',
                'Official scheduling and resource availability are outside this calculation.']}


def check_live(api, *, purpose, quota_reader=None, now=None):
    status = publish.kernel_status_name(api.kernels_status(RESEARCH_REFERENCE))
    if quota_reader is None:
        sys.path.insert(0, str(build.ROOT.parent))
        from _kapi import api_get
        quota_reader = lambda: api_get('/kernels/quota')
    return evaluate(quota_reader(), purpose=purpose, research_status=status, now=now)


def authenticated_api():
    credentials = json.loads((build.ROOT.parent / 'api.json').read_text(encoding='utf-8-sig'))
    os.environ['KAGGLE_API_TOKEN'] = credentials['key']
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--purpose', required=True, choices=['startup', 'publication'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = check_live(authenticated_api(), purpose=args.purpose)
    build.write_stable_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

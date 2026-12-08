import copy
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

import gpu_budget as budget

NOW = datetime(2026, 11, 2, 1, tzinfo=timezone.utc)


def quota(hours):
    return {'gpuQuota': {'totalTimeAllowed': {'seconds': int(hours * 3600)},
                        'timeUsed': {'seconds': 0}, 'timeReserved': {'seconds': 0}}}


@pytest.mark.parametrize('bad', [None, {'seconds': True}, {'seconds': -1},
    {'seconds': float('nan')}, {'seconds': 1.5}, {'nanos': 10**9}, {'nanos': -1},
    {'seconds': '1.5'}, {'seconds': 'NaN'}])
def test_invalid_duration_fails_closed(bad):
    with pytest.raises(ValueError):
        budget.duration_ns(bad)


def test_raw_seconds_and_nanos_preserve_threshold():
    raw = quota(11.5)
    result = budget.evaluate(raw, purpose='startup', research_status='COMPLETE', now=NOW)
    assert result['available_gpu_hours'] == 11.5
    raw['gpuQuota']['timeUsed'] = {'nanos': 1}
    with pytest.raises(RuntimeError, match='11.5'):
        budget.evaluate(raw, purpose='startup', research_status='COMPLETE', now=NOW)
    assert budget.duration_ns({'seconds': '12', 'nanos': 3}) == 12_000_000_003


@pytest.mark.parametrize('status', ['RUNNING', 'QUEUED', 'ERROR', 'FAILED', '', None])
def test_zero_reservation_does_not_permit_parallel_gpu(status):
    with pytest.raises(RuntimeError, match='Research must finish'):
        budget.evaluate(quota(30), purpose='startup', research_status=status, now=NOW)


def test_publication_floor_and_other_reservations():
    result = budget.evaluate(quota(10), purpose='publication', research_status='COMPLETE', now=NOW)
    assert result['required_gpu_hours'] == 10
    raw = quota(20)
    raw['gpuQuota']['timeReserved'] = {'seconds': 1}
    with pytest.raises(RuntimeError, match='reservation'):
        budget.evaluate(raw, purpose='publication', research_status='COMPLETE', now=NOW)


@pytest.mark.parametrize('when', [datetime(2026, 11, 2, 23, 59, tzinfo=timezone.utc),
                                  datetime(2026, 11, 2, 1)])
def test_deadline_is_utc_and_strict(when):
    with pytest.raises(RuntimeError, match='deadline'):
        budget.evaluate(quota(30), purpose='startup', research_status='COMPLETE', now=when)


def test_live_gate_is_read_only_and_uses_exact_reference():
    api = Mock()
    api.kernels_status.return_value = {'status': 'COMPLETE'}
    reader = Mock(return_value=quota(12))
    budget.check_live(api, purpose='startup', quota_reader=reader, now=NOW)
    api.kernels_status.assert_called_once_with(budget.RESEARCH_REFERENCE)
    reader.assert_called_once_with()
    api.kernels_push.assert_not_called()
    api.competition_submit_code.assert_not_called()

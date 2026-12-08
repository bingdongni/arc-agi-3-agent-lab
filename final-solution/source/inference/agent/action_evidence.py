"""Small, automatic action-effect contrasts from controller-owned observations.

No inferred rule is promoted to fact. Whole-color translations are checked
against complete pixel sets, rather than mistakenly measuring displaced edges.
The memory stores summaries and hashes, not another copy of the frame history.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

from inference.utils.grid_utils import ARC_COLOR_CHARS


def _digest(grid):
    return hashlib.sha256(bytes([len(grid), len(grid[0])]) + bytes(v for row in grid for v in row)).hexdigest()


def _bbox(points):
    return (min(r for r, c in points), min(c for r, c in points),
            max(r for r, c in points), max(c for r, c in points))


def describe_effect(before, after):
    """Return an observed text summary and a position-independent effect key."""
    if not before or not after:
        raise ValueError('Effect summaries require nonempty grids')
    if len(before) != len(after) or len(before[0]) != len(after[0]):
        return 'frame shape changed', ('shape', len(before), len(after))
    width = len(before[0])
    if any(len(row) != width for row in (*before, *after)):
        raise ValueError('Effect summaries require rectangular grids')
    changed, removed, added = [], {}, {}
    for r, (old_row, new_row) in enumerate(zip(before, after)):
        for c, (old, new) in enumerate(zip(old_row, new_row)):
            if old != new:
                changed.append((r, c))
                removed.setdefault(old, []).append((r, c))
                added.setdefault(new, []).append((r, c))
    if not changed:
        return 'settled pixels unchanged; hidden effects remain possible', ('unchanged',)
    colors = sorted(set(removed) | set(added), key=lambda color: (
        -(len(removed.get(color, ())) + len(added.get(color, ()))), color))
    details, features = [], []
    for color in colors[:4]:
        if not isinstance(color, int) or not 0 <= color < len(ARC_COLOR_CHARS):
            raise ValueError('Effect summaries require ARC colors 0..15')
        old_points = {(r, c) for r, row in enumerate(before) for c, v in enumerate(row) if v == color}
        new_points = {(r, c) for r, row in enumerate(after) for c, v in enumerate(row) if v == color}
        translation = None
        if 0 < len(old_points) == len(new_points) <= 64:
            old_min = (min(r for r, c in old_points), min(c for r, c in old_points))
            new_min = (min(r for r, c in new_points), min(c for r, c in new_points))
            dy, dx = new_min[0] - old_min[0], new_min[1] - old_min[1]
            if (dy or dx) and {(r + dy, c + dx) for r, c in old_points} == new_points:
                translation = (dy, dx)
        removed_count, added_count = len(removed.get(color, ())), len(added.get(color, ()))
        label = ARC_COLOR_CHARS[color]
        if translation is not None:
            details.append(f'all {label} pixels translate (drow,dcol)={translation}, n={len(old_points)}')
        else:
            details.append(f'{label} removed={removed_count}, added={added_count}')
        features.append((color, removed_count, added_count, translation))
    text = f'{len(changed)} changed cells in bbox(row,col)={_bbox(changed)}; ' + '; '.join(details)
    return text, ('changed', len(changed), tuple(features))


@dataclass(frozen=True)
class EffectRecord:
    level: int
    step: int
    action: str
    text: str
    feature: tuple


class ActionEvidence:
    def __init__(self, *, max_records=64, max_chars=800, max_alias_keys=128):
        self.max_records = max(1, int(max_records))
        self.max_chars = max(1, int(max_chars))
        self.max_alias_keys = max(1, int(max_alias_keys))
        self.clear()

    def clear(self):
        self._game = None
        self._last_step = -1
        self._records = []
        self._aliases = OrderedDict()
        self._latest = None
        self._ambiguity = ''

    def sync(self, history, *, game_id):
        if self._game != game_id:
            self.clear()
            self._game = game_id
        prior = None
        for entry in history:
            frame = entry.frame
            action = str(entry.action or '').strip()
            result = dict(entry.result or {})
            step = int(frame.step)
            if prior is None or step <= self._last_step or not action or result.get('executed') is False:
                prior = frame
                continue
            self._last_step = step
            self._latest = None
            self._ambiguity = ''
            if action.upper() == 'RESET' or result.get('automatic'):
                prior = frame
                continue
            if prior.level != frame.level or result.get('level_completed') or result.get('run_complete'):
                prior = frame
                continue
            text, feature = describe_effect(prior.grid, frame.grid)
            record = EffectRecord(prior.level, step, action, text, feature)
            key = (prior.level, _digest(prior.grid), action)
            after = _digest(frame.grid)
            previous = self._aliases.get(key)
            if previous is not None and previous[0] != after:
                self._ambiguity = (
                    f'At steps {previous[1]} and {step}, the same observed before-frame and action '
                    'produced different after-frames. Hidden state/stochasticity is unresolved.'
                )
            self._aliases[key] = (after, step)
            self._aliases.move_to_end(key)
            while len(self._aliases) > self.max_alias_keys:
                self._aliases.popitem(last=False)
            self._records.append(record)
            self._records = self._records[-self.max_records:]
            self._latest = record
            prior = frame

    def render(self):
        latest = self._latest
        if latest is None:
            return ''
        lines = ['Observed action effects (examples, not universal rules):']
        lines.append(f'L{latest.level} step {latest.step} {latest.action}: {latest.text}')
        if self._ambiguity:
            lines.append(self._ambiguity)
        kind = latest.action.split('(', 1)[0]
        features = {latest.feature}
        for record in reversed(self._records[:-1]):
            if record.action.split('(', 1)[0] != kind or record.feature in features:
                continue
            candidate = f'Earlier L{record.level} step {record.step} {record.action}: {record.text}'
            if len('\n'.join(lines + [candidate])) > self.max_chars:
                continue
            lines.append(candidate)
            features.add(record.feature)
            if len(features) == 3:
                break
        return '\n'.join(lines)[:self.max_chars]

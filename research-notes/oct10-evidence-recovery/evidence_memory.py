"""Traceable visual evidence; no game-specific semantics or state equivalence."""
import hashlib
import json
from collections import Counter


COLOR_CHARS = "WwgGcBMPRbSYOrNp"
OUTCOME_FLAGS = ("game_over", "level_completed", "run_complete")


def frame_grid(frame):
    if frame is None:
        return ()
    raw = getattr(frame, "grid", None)
    if raw is None:
        raw = getattr(frame, "_grid", ())
    return raw


def visual_key(frame):
    if frame is None:
        return None
    grid = frame_grid(frame)
    h = hashlib.blake2b(digest_size=16)
    # Row separators and lengths preserve irregular shapes as well as pixels.
    for row in grid:
        h.update(json.dumps(list(row), separators=(",", ":")).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def color_label(value):
    if isinstance(value, int) and 0 <= value < len(COLOR_CHARS):
        return COLOR_CHARS[value]
    return str(value)


def pixel_delta(before, after):
    a, b = frame_grid(before), frame_grid(after)
    a_shape, b_shape = tuple(map(len, a)), tuple(map(len, b))
    if a_shape != b_shape:
        return {"changed_cells": None, "shape_changed": True,
                "before_rows": list(a_shape), "after_rows": list(b_shape)}
    count, r0, c0, r1, c1 = 0, len(b), max(b_shape, default=0), -1, -1
    pairs, examples = Counter(), []
    for r, (old_row, new_row) in enumerate(zip(a, b)):
        for c, (old, new) in enumerate(zip(old_row, new_row)):
            if old == new:
                continue
            count += 1
            r0, c0, r1, c1 = min(r0, r), min(c0, c), max(r1, r), max(c1, c)
            pair = color_label(old) + ">" + color_label(new)
            pairs[pair] += 1
            if len(examples) < 6:
                examples.append([r, c, color_label(old), color_label(new)])
    return {"changed_cells": count, "shape_changed": False,
            "bbox": [r0, c0, r1, c1] if count else None,
            "color_changes": dict(sorted(pairs.items())), "sample_cells": examples}


def _entry_key(entry):
    frame = getattr(entry, "frame", None)
    result = getattr(entry, "result", {}) or {}
    return (str(getattr(entry, "action", "")), getattr(frame, "level", None),
            getattr(frame, "step", None), visual_key(frame),
            json.dumps(result, sort_keys=True, default=str, separators=(",", ":")))


class EvidenceIndex:
    def __init__(self):
        self.clear()

    def clear(self):
        self.records = []
        self.history = []
        self.processed = 0
        self.first_key = None
        self.last_key = None
        self.attempts = {}

    def observe(self, history):
        history = history or []
        if self.processed and (
            len(history) < self.processed
            or not history
            or _entry_key(history[0]) != self.first_key
            or _entry_key(history[self.processed - 1]) != self.last_key
        ):
            self.clear()
        self.history = history
        for i in range(self.processed, len(history)):
            entry = history[i]
            after = getattr(entry, "frame", None)
            before = getattr(history[i - 1], "frame", None) if i else None
            action = str(getattr(entry, "action", "") or "").strip()
            if not action or before is None or after is None:
                continue
            level = getattr(before, "level", getattr(after, "level", None))
            reset = action.upper() == "RESET"
            if reset:
                level = getattr(after, "level", level)
                self.attempts[level] = self.attempts.get(level, 0) + 1
            result = getattr(entry, "result", {}) or {}
            rec = {"history_index": i, "level": level,
                   "attempt": self.attempts.get(level, 0), "action": action,
                   "before_step": getattr(before, "step", None),
                   "after_step": getattr(after, "step", None),
                   "before_visual": visual_key(before), "after_visual": visual_key(after),
                   "reset": reset, "after_level": getattr(after, "level", None),
                   "outcomes": [k for k in OUTCOME_FLAGS if result.get(k) is True],
                   "delta": pixel_delta(before, after)}
            self.records.append(rec)
        self.processed = len(history)
        self.first_key = _entry_key(history[0]) if history else None
        self.last_key = _entry_key(history[-1]) if history else None

    def _touches(self, rec, bbox):
        r0, c0, r1, c1 = bbox
        i = rec["history_index"]
        before, after = frame_grid(self.history[i - 1].frame), frame_grid(self.history[i].frame)
        for r in range(max(0, r0), min(max(len(before), len(after)), r1 + 1)):
            old_row = before[r] if r < len(before) else ()
            new_row = after[r] if r < len(after) else ()
            for c in range(max(0, c0), min(max(len(old_row), len(new_row)), c1 + 1)):
                if c >= len(old_row) or c >= len(new_row) or old_row[c] != new_row[c]:
                    return True
        return False

    def find(self, *, action=None, level=None, attempt=None, outcome=None,
             bbox=None, color=None, same_visual=None, limit=6, offset=0):
        """Inclusive bbox=(r0,c0,r1,c1). 'unchanged' means identical pixels only."""
        limit, offset = max(0, min(24, int(limit))), max(0, int(offset))
        if bbox is not None:
            if len(bbox) != 4:
                raise ValueError("bbox must be (r0,c0,r1,c1), inclusive")
            bbox = tuple(int(v) for v in bbox)
            if bbox[0] > bbox[2] or bbox[1] > bbox[3]:
                raise ValueError("bbox bounds are reversed")
        matches = []
        for rec in reversed(self.records):
            if action is not None and rec["action"].upper() != str(action).strip().upper():
                continue
            if level is not None and rec["level"] != level:
                continue
            if attempt is not None and rec["attempt"] != attempt:
                continue
            if same_visual is not None and rec["before_visual"] != same_visual:
                continue
            if outcome == "unchanged" and rec["delta"].get("changed_cells") != 0:
                continue
            if outcome == "changed" and not (rec["delta"].get("shape_changed") or rec["delta"].get("changed_cells")):
                continue
            if outcome == "reset" and not rec["reset"]:
                continue
            if outcome not in (None, "unchanged", "changed", "reset") and outcome not in rec["outcomes"]:
                continue
            if color is not None and not any(str(color) in pair.split(">") for pair in rec["delta"].get("color_changes", {})):
                continue
            if bbox is not None and not self._touches(rec, bbox):
                continue
            matches.append(rec)
        selected = json.loads(json.dumps(matches[offset:offset + limit]))
        return {"total_matches": len(matches), "offset": offset, "records": selected,
                "note": "Recorded visual transitions only; identical pixels do not imply identical hidden state. history[i-1] and history[i] contain the original frames for history_index=i."}

    def prompt_records(self, current, limit=3):
        if limit <= 0:
            return []
        level, key = getattr(current, "level", None), visual_key(current)
        recent = [r for r in self.records if r["level"] == level and not r["reset"]]
        selected = recent[-1:]
        candidates = [r for r in reversed(recent[:-1]) if r["before_visual"] == key]
        candidates += [r for r in reversed(recent[:-1]) if r["outcomes"]]
        # Keep a successful earlier-level example after language context eviction.
        candidates += [r for r in reversed(self.records) if "level_completed" in r["outcomes"]]
        seen = {r["history_index"] for r in selected}
        for rec in candidates:
            if len(selected) >= limit:
                break
            if rec["history_index"] not in seen:
                selected.append(rec)
                seen.add(rec["history_index"])
            if len(selected) >= limit:
                break
        return selected


def compact_record(rec):
    d = rec["delta"]
    flags = ",".join(rec["outcomes"]) or "no terminal flag"
    changes = "shape changed" if d.get("shape_changed") else f"{d.get('changed_cells')} changed pixels"
    pairs = d.get("color_changes", {})
    shown_pairs = dict(sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:6])
    more = f" (+{len(pairs)-6} further color pairs)" if len(pairs) > 6 else ""
    return (f"history[{rec['history_index']}]: L{rec['level']} attempt {rec['attempt']} "
            f"{rec['action']} -> {changes}, bbox={d.get('bbox')}, "
            f"colors={shown_pairs}{more}; {flags}.")

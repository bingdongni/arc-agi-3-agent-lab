"""CodeGenAgent v17 - bounded executable-world-model agent for ARC-AGI-3.

Based on Tufa Labs' ToolAgent (Milestone 1 winner) approach, adapted to use
vLLM with the Qwen3.6-35B-FP8 model and a subprocess Python sandbox.

Key architectural change from v1: sandbox subprocess + real-time action callback.
  v1 DEFECT: action() only recorded actions without executing them — LLM could
             never see the effect of its actions, resulting in 0 levels completed.
  v2 FIX:    sandbox sends JSON to host via stdout when action() is called;
             host executes env.step(), returns refreshed state to sandbox;
             sandbox updates current_frame/history/valid_actions etc.
             Now action() is REAL and LLM can observe consequences.

Architecture:
    1. Grid Utilities: ASCII formatting, color coding for grid visualization
    2. Segmentation: Moore-neighborhood contour tracing (Tufa's segment_layer)
    3. Action Name Mapping: Engine ↔ Model action name translation
    4. Sandbox Bootstrap Script: Subprocess code with stdin/stdout JSON protocol
    5. Sandbox Runner: Host-side subprocess manager with action_handler callback
    6. LLM Interface: vLLM OpenAI-compatible inference with required Python tools
    7. Tool-Call Parser: Qwen3-style <function=name><parameter=key> parsing
    8. Prompts: Tufa-style system prompt with segmentation emphasis
    9. CodeGenAgent: Main agent orchestrating LLM + sandbox + env.step()
   10. Game Runner: GameSession managing play loop, auto-RESET, submission
   11. main(): Entry point with env-var configuration

Target hardware: Kaggle RTX Pro 6000 (Blackwell, compute capability 12.0)
Target runtime: ~135 games in 9 hours
"""

from __future__ import annotations

import contextlib
import math
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import urllib.request
import urllib.error
from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("codegen_v17")


# ===========================================================================
# 1. GRID UTILITIES
# ===========================================================================

ARC_COLOR_CHARS = "WwgGcBMPRbSYOrNp"
ARC_COLOR_LEGEND = (
    "W=white, w=light gray, g=gray, G=dark gray, c=charcoal, "
    "B=black, M=magenta, P=pink, R=red, b=blue, S=sky blue, "
    "Y=yellow, O=orange, r=dark red, N=light green, p=purple"
)

# ARC color index → RGB mapping (for grid image rendering)
ARC_COLOR_RGB: dict[int, tuple[int, int, int]] = {
    0:  (255, 255, 255),  # white
    1:  (204, 204, 204),  # light gray
    2:  (153, 153, 153),  # gray
    3:  (102, 102, 102),  # dark gray
    4:  (51,  51,  51),   # charcoal
    5:  (0,   0,   0),    # black
    6:  (229, 58,  163),  # magenta
    7:  (255, 123, 204),  # pink
    8:  (249, 60,  49),   # red
    9:  (30,  147, 255),  # blue
    10: (136, 216, 241),  # sky blue
    11: (255, 220, 0),    # yellow
    12: (255, 133, 27),   # orange
    13: (146, 18,  49),   # dark red
    14: (79,  204, 48),   # light green
    15: (163, 86,  214),  # purple
}


def grid_to_png_data_url(grid: list, upscale: int = 4) -> str:
    """Convert a numeric grid (list of lists, values 0-15) to a base64 PNG data URL.

    Renders each cell as a single pixel with the ARC color palette,
    then upscales with nearest-neighbor interpolation for crisp edges.
    """
    if not grid or not grid[0]:
        return ""
    try:
        from PIL import Image
        import io, base64
    except ImportError:
        return ""

    rows = len(grid)
    cols = len(grid[0])
    img = Image.new("RGB", (cols, rows), ARC_COLOR_RGB[0])
    pixels = img.load()
    for r in range(rows):
        for c in range(cols):
            v = int(grid[r][c])
            pixels[c, r] = ARC_COLOR_RGB.get(v, ARC_COLOR_RGB[0])

    if upscale > 1:
        img = img.resize((cols * upscale, rows * upscale), Image.Resampling.NEAREST)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def format_grid_ascii(grid: list) -> str:
    """Convert a numeric grid (list of lists, values 0-15) to letter-coded ASCII."""
    if not grid:
        return "(empty grid)"
    lines = []
    for row in grid:
        line = []
        for val in row:
            v = int(val)
            if 0 <= v < len(ARC_COLOR_CHARS):
                line.append(ARC_COLOR_CHARS[v])
            else:
                line.append("?")
        lines.append("".join(line))
    return "\n".join(lines)


# ===========================================================================
# 2. SEGMENTATION — Tufa's segment_layer (Moore neighborhood)
# ===========================================================================
# Pure standard-library implementation for embedding into sandbox bootstrap.
# Uses: 4-connected flood fill, Moore-neighborhood clockwise contour tracing,
#        corner-point simplification, SHA1 object hash, containment & adjacency.

# This source is embedded verbatim into _SANDBOX_BOOTSTRAP below.
_SEGMENTATION_SOURCE = textwrap.dedent(r"""
import hashlib
import os
from collections import deque

_COLOR_CHARS = "WwgGcBMPRbSYOrNp"


def segment_layer(grid, color_chars=None):
    # Parse a 2D grid into objects with properties, containment, and adjacency.
    # Returns dict with 'nodes' and 'adjacency_list'.
    # Each node: id, color (char), hash, pixels (count), boundary (corner points),
    #            children (contained object ids), bbox, center.
    if color_chars is None:
        color_chars = _COLOR_CHARS
    if not grid or not grid[0]:
        return {"nodes": [], "adjacency_list": []}
    h, w = len(grid), len(grid[0])

    # Auto-detect background (most common color)
    counts = {}
    for r in range(h):
        for c in range(w):
            v = int(grid[r][c])
            counts[v] = counts.get(v, 0) + 1
    background = max(counts, key=counts.get) if counts else 0

    visited = [[False] * w for _ in range(h)]
    raw_nodes = []  # (id, color_val, pixel_list, bbox)

    node_id = 0
    for r in range(h):
        for c in range(w):
            v = int(grid[r][c])
            if v == background or visited[r][c]:
                continue
            # 4-connected flood fill
            queue = deque([(r, c)])
            visited[r][c] = True
            pixels = [(r, c)]
            color = v
            min_r = max_r = r
            min_c = max_c = c
            while queue:
                cr, cc = queue.popleft()
                min_r = min(min_r, cr)
                max_r = max(max_r, cr)
                min_c = min(min_c, cc)
                max_c = max(max_c, cc)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and int(grid[nr][nc]) == color:
                        visited[nr][nc] = True
                        queue.append((nr, nc))
                        pixels.append((nr, nc))

            raw_nodes.append((node_id, color, pixels, (min_r, min_c, max_r, max_c)))
            node_id += 1

    # Build result nodes with boundary and hash
    nodes = []
    pixel_set_map = {}
    for nid, color_val, pixels, (r1, c1, r2, c2) in raw_nodes:
        pixel_set = set(pixels)
        pixel_set_map[nid] = pixel_set
        boundary = _trace_outer_contour(pixel_set, r1, c1, r2, c2)
        corners = _corner_points(boundary)
        obj_hash = _object_hash(pixels, r1, c1, color_val)
        color_char = color_chars[color_val] if color_val < len(color_chars) else "?"
        center_r = sum(p[0] for p in pixels) // max(len(pixels), 1)
        center_c = sum(p[1] for p in pixels) // max(len(pixels), 1)
        nodes.append({
            "id": nid,
            "color": color_char,
            "hash": obj_hash,
            "pixels": len(pixels),
            "boundary": corners,
            "children": [],
            "bbox": [r1, c1, r2, c2],
            "center": [center_r, center_c],
        })

    # Compute containment (children)
    for i, (nid_i, _, _, (r1i, c1i, r2i, c2i)) in enumerate(raw_nodes):
        pset_i = pixel_set_map[nid_i]
        for j, (nid_j, _, pixels_j, (r1j, c1j, r2j, c2j)) in enumerate(raw_nodes):
            if i == j:
                continue
            # Check if j's bbox is strictly inside i's bbox
            if r1j > r1i and r2j < r2i and c1j > c1i and c2j < c2i:
                # Verify all border pixels of j are adjacent to i
                is_inside = True
                for pr, pc in pixels_j:
                    is_border = False
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = pr + dr, pc + dc
                        if (nr, nc) not in pixel_set_map.get(nid_j, set()):
                            is_border = True
                            break
                    if is_border:
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            if (pr + dr, pc + dc) in pset_i:
                                break
                        else:
                            is_inside = False
                            break
                if is_inside:
                    nodes[i]["children"].append(nid_j)

    # Compute adjacency
    adjacency_list = []
    for i in range(len(raw_nodes)):
        for j in range(i + 1, len(raw_nodes)):
            nid_i = raw_nodes[i][0]
            nid_j = raw_nodes[j][0]
            pset_i = pixel_set_map[nid_i]
            pset_j = pixel_set_map[nid_j]
            # Check proximity (Manhattan distance <= 2)
            close = False
            # Quick bbox check first
            bi = raw_nodes[i][3]
            bj = raw_nodes[j][3]
            if (bi[0] - bj[2] > 3 or bj[0] - bi[2] > 3 or
                bi[1] - bj[3] > 3 or bj[1] - bi[3] > 3):
                continue
            # Sample pixel check
            for pr, pc in list(pset_i)[:50]:
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        if (pr + dr, pc + dc) in pset_j:
                            close = True
                            break
                    if close:
                        break
                if close:
                    break
            if close:
                adjacency_list.append([nid_i, nid_j])

    return {"nodes": nodes, "adjacency_list": adjacency_list}


def _trace_outer_contour(pixel_set, min_r, min_c, max_r, max_c):
    # Moore-neighborhood clockwise contour tracing.
    # Returns list of [r, c] boundary points in clockwise order.
    if not pixel_set:
        return []
    # Find starting point: topmost-leftmost pixel
    start = None
    for c in range(min_c, max_c + 1):
        if (min_r, c) in pixel_set:
            start = (min_r, c)
            break
    if start is None:
        start = min(pixel_set)

    # Moore neighborhood: 8 directions clockwise from "up"
    # Directions: 0=up, 1=up-right, 2=right, 3=down-right,
    #             4=down, 5=down-left, 6=left, 7=up-left
    DR = [-1, -1, 0, 1, 1, 1, 0, -1]
    DC = [0, 1, 1, 1, 0, -1, -1, -1]

    contour = [list(start)]
    current = start
    # Direction we came from to enter start: from "above" (direction 4=down)
    enter_dir = 4

    max_steps = len(pixel_set) * 4 + 10
    for _ in range(max_steps):
        # Start searching from (enter_dir + 1) % 8 clockwise
        search_start = (enter_dir + 1) % 8
        found = False
        for step in range(8):
            d = (search_start + step) % 8
            nr, nc = current[0] + DR[d], current[1] + DC[d]
            if (nr, nc) in pixel_set:
                if (nr, nc) != start:
                    contour.append([nr, nc])
                current = (nr, nc)
                enter_dir = (d + 4) % 8  # Opposite direction
                found = True
                break
        if not found:
            break
        if current == start:
            break

    return contour


def _corner_points(boundary):
    # Simplify contour to corner points (direction changes).
    if len(boundary) <= 2:
        return boundary
    corners = []
    n = len(boundary)
    for i in range(n):
        prev = boundary[(i - 1) % n]
        curr = boundary[i]
        nxt = boundary[(i + 1) % n]
        dr1 = curr[0] - prev[0]
        dc1 = curr[1] - prev[1]
        dr2 = nxt[0] - curr[0]
        dc2 = nxt[1] - curr[1]
        if dr1 != dr2 or dc1 != dc2:
            corners.append(curr)
    return corners if corners else boundary[:4]


def _object_hash(pixels, min_r, min_c, color):
    # Position-independent SHA1 hash of object shape.
    parts = ";".join(
        f"{r - min_r},{c - min_c}" for r, c in sorted(pixels)[:80]
    )
    raw = f"{color}|{parts}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


# Preserve the legacy approximation solely for controlled ablation.
_legacy_segment_layer = segment_layer

_TUFA_ORTH = ((-1, 0), (1, 0), (0, -1), (0, 1))
_TUFA_CW = (
    (-1, -1), (-1, 0), (-1, 1), (0, 1),
    (1, 1), (1, 0), (1, -1), (0, -1),
)
_TUFA_CW_INDEX = {off: i for i, off in enumerate(_TUFA_CW)}


def _tufa_trace_outer_contour(cells, start):
    # Verbatim Tufa Moore-neighbour trace with Jacob's stopping criterion.
    if len(cells) == 1:
        return [start]

    contour = [start]
    b = start
    prev = (start[0], start[1] - 1)
    second = None
    for _ in range(8 * len(cells) + 16):
        idx = _TUFA_CW_INDEX[(prev[0] - b[0], prev[1] - b[1])]
        nxt = None
        for k in range(1, 9):
            off = _TUFA_CW[(idx + k) % 8]
            cand = (b[0] + off[0], b[1] + off[1])
            if cand in cells:
                nxt = cand
                back = _TUFA_CW[(idx + k - 1) % 8]
                new_prev = (b[0] + back[0], b[1] + back[1])
                break
        if nxt is None:
            break
        if second is None:
            second = nxt
        elif b == start and nxt == second:
            break
        contour.append(nxt)
        prev, b = new_prev, nxt

    if len(contour) > 1 and contour[-1] == contour[0]:
        contour.pop()
    return contour


def _tufa_corner_points(contour):
    if len(contour) <= 2:
        return list(contour)
    corners = []
    for i in range(len(contour)):
        prev = contour[i - 1]
        cur = contour[i]
        nxt = contour[(i + 1) % len(contour)]
        d_in = (cur[0] - prev[0], cur[1] - prev[1])
        d_out = (nxt[0] - cur[0], nxt[1] - cur[1])
        if d_in != d_out:
            corners.append(cur)
    return corners


def _tufa_object_hash(cells, color):
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    norm = sorted((r - min_r, c - min_c) for r, c in cells)
    payload = repr((color, norm)).encode()
    return hashlib.sha1(payload).hexdigest()[:16]


def _tufa_segment_layer(layer, color_chars):
    height = len(layer)
    width = len(layer[0]) if height else 0

    comp_id = [[-1] * width for _ in range(height)]
    components = []
    for sr in range(height):
        for sc in range(width):
            if comp_id[sr][sc] != -1:
                continue
            value = layer[sr][sc]
            cid = len(components)
            cells = set()
            stack = [(sr, sc)]
            comp_id[sr][sc] = cid
            while stack:
                r, c = stack.pop()
                cells.add((r, c))
                for dr, dc in _TUFA_ORTH:
                    nr, nc = r + dr, c + dc
                    if (
                        0 <= nr < height
                        and 0 <= nc < width
                        and comp_id[nr][nc] == -1
                        and layer[nr][nc] == value
                    ):
                        comp_id[nr][nc] = cid
                        stack.append((nr, nc))
            components.append({"value": int(value), "cells": cells, "start": (sr, sc)})

    n = len(components)
    adj_pairs = set()
    for r in range(height):
        for c in range(width):
            cid = comp_id[r][c]
            if r + 1 < height and comp_id[r + 1][c] != cid:
                other = comp_id[r + 1][c]
                adj_pairs.add((min(cid, other), max(cid, other)))
            if c + 1 < width and comp_id[r][c + 1] != cid:
                other = comp_id[r][c + 1]
                adj_pairs.add((min(cid, other), max(cid, other)))
    adjacency_list = sorted([a, b] for a, b in adj_pairs)

    enclosers = [set() for _ in range(n)]
    for b in range(n):
        reached = [[False] * width for _ in range(height)]
        stack = []
        for r in range(height):
            for c in (0, width - 1):
                if width and comp_id[r][c] != b and not reached[r][c]:
                    reached[r][c] = True
                    stack.append((r, c))
        for c in range(width):
            for r in (0, height - 1):
                if height and comp_id[r][c] != b and not reached[r][c]:
                    reached[r][c] = True
                    stack.append((r, c))
        while stack:
            r, c = stack.pop()
            for dr, dc in _TUFA_ORTH:
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < height
                    and 0 <= nc < width
                    and not reached[nr][nc]
                    and comp_id[nr][nc] != b
                ):
                    reached[nr][nc] = True
                    stack.append((nr, nc))
        for a in range(n):
            if a == b:
                continue
            ar, ac = components[a]["start"]
            if not reached[ar][ac]:
                enclosers[a].add(b)

    children = [[] for _ in range(n)]
    for a in range(n):
        if enclosers[a]:
            parent = max(enclosers[a], key=lambda e: (len(enclosers[e]), -e))
            children[parent].append(a)
    for child_list in children:
        child_list.sort()

    nodes = []
    for cid in range(n):
        comp = components[cid]
        color = color_chars[max(0, min(15, comp["value"]))]
        boundary = _tufa_corner_points(
            _tufa_trace_outer_contour(comp["cells"], comp["start"])
        )
        min_r = min(r for r, _ in comp["cells"])
        min_c = min(c for _, c in comp["cells"])
        max_r = max(r for r, _ in comp["cells"])
        max_c = max(c for _, c in comp["cells"])
        center_r = sum(r for r, _ in comp["cells"]) // len(comp["cells"])
        center_c = sum(c for _, c in comp["cells"]) // len(comp["cells"])
        nodes.append({
            "id": cid,
            "color": color,
            "hash": _tufa_object_hash(comp["cells"], color),
            "pixels": len(comp["cells"]),
            "boundary": [[r, c] for r, c in boundary],
            "children": children[cid],
            "bbox": [min_r, min_c, max_r, max_c],
            "center": [center_r, center_c],
        })
    return {"nodes": nodes, "adjacency_list": adjacency_list}


def segment_layer(grid, color_chars=None):
    if color_chars is None:
        color_chars = _COLOR_CHARS
    flag = os.getenv("ARC_TUFA_EXACT_SEGMENTATION")
    exact = flag is None or flag.strip().lower() not in {"0", "false", "no", "off"}
    if exact:
        return _tufa_segment_layer(grid, color_chars)
    return _legacy_segment_layer(grid, color_chars)
""")

# Also expose segment_layer as a module-level function for direct use.
# We exec the same source so there is no code duplication.
_seg_ns = {}
exec(compile(_SEGMENTATION_SOURCE, "<segmentation>", "exec"), _seg_ns)
segment_layer = _seg_ns["segment_layer"]
ARC_COLOR_CHARS = _seg_ns.get("_COLOR_CHARS", "WwgGcBMPRbSYOrNp")


# ===========================================================================
# 3. ACTION NAME MAPPING (Tufa-style)
# ===========================================================================

ENGINE_TO_MODEL = {
    "ACTION1": "UP",
    "ACTION2": "DOWN",
    "ACTION3": "LEFT",
    "ACTION4": "RIGHT",
    "ACTION5": "SPACE",
    "ACTION6": "MOUSE",
    "RESET": "RESET",
}
MODEL_TO_ENGINE = {v: k for k, v in ENGINE_TO_MODEL.items()}


def to_model_action(name: str) -> str:
    """Convert engine action name (e.g. ACTION6) to model name (e.g. MOUSE)."""
    return ENGINE_TO_MODEL.get(name, name)


def to_engine_action(name: str) -> str:
    """Convert model action name (e.g. MOUSE) to engine name (e.g. ACTION6)."""
    return MODEL_TO_ENGINE.get(name.upper(), name.upper())


def to_model_actions(names: list) -> list:
    """Batch-convert engine action names to model names."""
    return [to_model_action(n) for n in names]


def _format_action_display(action_name: str, action_data: dict = None) -> str:
    data = action_data or {}
    if action_name in ("ACTION6", "MOUSE"):
        row_value = data.get("y") if "y" in data else data.get("row")
        col_value = data.get("x") if "x" in data else data.get("col")
        if row_value is None or col_value is None:
            return "MOUSE(invalid coordinates)"
        row = int(row_value)
        col = int(col_value)
        return f"MOUSE(row={row}, col={col})"
    return to_model_action(action_name)


def normalize_valid_actions(raw_actions: Any) -> list:
    """Normalize valid_actions from env to a clean list of engine action name strings.

    SDK's FrameDataRaw.available_actions returns a list of integer action IDs
    (e.g., [1, 2, 3, 4, 5, 6]). We convert these to "ACTION{N}" format.
    """
    result = []
    for a in raw_actions:
        if isinstance(a, str):
            result.append(a)
        elif isinstance(a, int):
            # Integer action ID from available_actions → "ACTION1", "ACTION6", etc.
            result.append(f"ACTION{a}")
        elif hasattr(a, "name"):
            # GameAction enum (from env.action_space)
            result.append(a.name)
        elif hasattr(a, "value"):
            result.append(f"ACTION{a.value}" if isinstance(a.value, int) else str(a.value))
        else:
            result.append(str(a))
    # Filter out RESET (not a playable action)
    return [a for a in result if a != "RESET"]


def engine_action_names(env: Any) -> list:
    """Extract engine action names from an Arcade environment's available_actions."""
    try:
        available = env.observation_space.available_actions
    except Exception as exc:
        logger.warning("Could not read available_actions; failing closed: %s", exc)
        return []
    return normalize_valid_actions(available)


# ===========================================================================
# 4. SANDBOX BOOTSTRAP SCRIPT (Tufa-style subprocess)
# ===========================================================================
# This Python script is sent to a subprocess via `python -I -S -c SCRIPT`.
# The subprocess communicates with the host via stdin/stdout JSON protocol.
# When LLM-generated code calls action(), the subprocess sends a JSON message
# to the host, which executes env.step() and returns the refreshed state.

_SANDBOX_BOOTSTRAP = textwrap.dedent(r"""
import builtins
import sys
import json
import io
import os
import contextlib
import traceback as _traceback

# Save original stdout/stdin before any redirection happens
_REAL_STDOUT = sys.stdout
_REAL_STDIN = sys.stdin

_SAFE_MODULES = {
    "bisect", "collections", "copy", "fractions", "functools", "heapq",
    "itertools", "json", "math", "operator", "random", "re",
    "statistics", "string",
}
_SAFE_BUILTINS = {
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
    "callable", "chr", "complex", "dict", "dir", "divmod", "enumerate",
    "Exception", "filter", "float", "format", "frozenset", "getattr",
    "hasattr", "hash", "hex", "int", "isinstance", "issubclass", "iter",
    "len", "list", "map", "max", "min", "next", "oct", "ord", "pow",
    "print", "range", "repr", "reversed", "round", "RuntimeError", "set",
    "slice", "sorted", "str", "sum", "tuple", "TypeError", "type",
    "ValueError", "zip",
}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = str(name or "").split(".", 1)[0]
    if root not in _SAFE_MODULES:
        raise ImportError(f"Module '{name}' is not allowed in the sandbox.")
    return builtins.__import__(name, globals, locals, fromlist, level)

# ── Startup handshake ──
# Send READY signal to confirm sandbox process is alive and pipes work
_REAL_STDOUT.write("READY\n")
_REAL_STDOUT.flush()

# ── Segmentation source (embedded, pure stdlib) ──
""" + _SEGMENTATION_SOURCE.strip() + r"""

_COLOR_CHARS = "WwgGcBMPRbSYOrNp"


def format_grid_ascii(grid):
    if not grid:
        return "(empty grid)"
    lines = []
    for row in grid:
        line = []
        for val in row:
            v = int(val)
            if 0 <= v < len(_COLOR_CHARS):
                line.append(_COLOR_CHARS[v])
            else:
                line.append("?")
        lines.append("".join(line))
    return chr(10).join(lines)


# ── I/O helpers: line-delimited JSON over stdin/stdout ──

def _send(obj):
    # Write a JSON object as a single line to stdout.
    _REAL_STDOUT.write(json.dumps(obj, separators=(',', ':')) + chr(10))
    _REAL_STDOUT.flush()


def _recv():
    # Read a single JSON line from stdin.
    line = _REAL_STDIN.readline()
    if not line:
        raise RuntimeError("Sandbox: EOF on stdin (host closed)")
    return json.loads(line.strip())


# ── View classes ──

class FrameView:
    # Lightweight frame view exposed to sandboxed code.
    def __init__(self, *, ascii, step, level, shape, grid, valid_actions=None):
        self.ascii = ascii
        self.step = step
        self.level = level
        self.shape = tuple(shape)
        self._valid_actions = tuple(valid_actions or [])
        self._grid = grid
        self._segmentation = None

    @property
    def segmentation(self):
        if self._segmentation is None:
            self._segmentation = segment_layer(self._grid, _COLOR_CHARS)
        return self._segmentation

    @property
    def valid_actions(self):
        return list(self._valid_actions)

    def __repr__(self):
        return f"FrameView(level={self.level}, step={self.step}, shape={self.shape[0]}x{self.shape[1]})"


class HistoryEntryView:
    # One entry in the action history.
    def __init__(self, *, action, frame, result=None):
        self.action = action
        self.frame = frame
        self.result = dict(result) if isinstance(result, dict) else {}

    def __repr__(self):
        return f"HistoryEntry(action={self.action!r})"


class TransitionView:
    # A before->after transition from an action().
    def __init__(self, *, action, before_frame, after_frame, result):
        self.action = action
        self.before_frame = before_frame
        self.after_frame = after_frame
        self.frame = after_frame  # alias
        self.result = dict(result) if isinstance(result, dict) else {}

    def __repr__(self):
        return f"Transition(action={self.action!r})"


# ── Payload → view object builders ──

def _frame_from_payload(payload, valid_actions=None):
    # Build a FrameView from a JSON payload dict.
    if payload is None:
        return None
    grid = payload.get("grid", [])
    ascii_str = payload.get("ascii") or format_grid_ascii(grid)
    return FrameView(
        ascii=ascii_str,
        step=payload.get("step", 0),
        level=payload.get("level", 1),
        shape=payload.get("shape", [len(grid), len(grid[0]) if grid else 0]),
        grid=grid,
        valid_actions=payload.get("valid_actions", valid_actions or []),
    )


def _history_from_payload(payload_list):
    # Build a list of HistoryEntryView from a JSON payload list.
    if not payload_list:
        return []
    result = []
    for entry in payload_list:
        frame_payload = entry.get("frame")
        result.append(HistoryEntryView(
            action=entry.get("action", ""),
            frame=_frame_from_payload(
                frame_payload,
                valid_actions=entry.get("valid_actions", []),
            ) if frame_payload else None,
            result=entry.get("result"),
        ))
    return result


def _transitions_from_history(history_entries, last_action_result):
    # Build TransitionView list from history entries.
    transitions = []
    for i in range(1, len(history_entries)):
        transition_result = history_entries[i].result
        if not transition_result and i == len(history_entries) - 1:
            transition_result = last_action_result
        transitions.append(TransitionView(
            action=history_entries[i].action,
            before_frame=history_entries[i - 1].frame,
            after_frame=history_entries[i].frame,
            result=transition_result,
        ))
    return transitions


# ── State refresh ──

# These are the globals that LLM code can access
runtime_globals = {}


def _refresh_state(state_payload):
    # Refresh runtime variables from a state payload dict.
    global runtime_globals
    current_valid_actions = [str(x) for x in state_payload.get("valid_actions", [])]
    current_frame = _frame_from_payload(
        state_payload.get("current_frame"),
        valid_actions=current_valid_actions,
    )
    history = _history_from_payload(state_payload.get("history"))
    last_action_result = state_payload.get("last_action_result")
    transitions = _transitions_from_history(history, last_action_result or {})
    last_transition = transitions[-1] if transitions else None

    runtime_globals["current_frame"] = current_frame
    runtime_globals["history"] = history
    runtime_globals["transitions"] = transitions
    runtime_globals["last_transition"] = last_transition
    runtime_globals["previous_frame"] = last_transition.before_frame if last_transition else None
    runtime_globals["valid_actions"] = current_valid_actions
    runtime_globals["last_action_result"] = dict(last_action_result) if isinstance(last_action_result, dict) else {}
    runtime_globals["last_action"] = state_payload.get("last_action") or None
    runtime_globals["last_action_frame"] = (
        current_frame if state_payload.get("last_action") else None
    )


# ── Action normalization ──

_ENGINE_TO_MODEL = {
    "ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT",
    "ACTION4": "RIGHT", "ACTION5": "SPACE", "ACTION6": "MOUSE",
    "RESET": "RESET",
}
_MODEL_TO_ENGINE = {v: k for k, v in _ENGINE_TO_MODEL.items()}


def _normalize_actions(actions):
    # Normalize actions to the format expected by the host.
    # Accepts: str, dict, or list. Returns list of action dicts.
    if isinstance(actions, str):
        model_name = actions.upper()
        engine_name = _MODEL_TO_ENGINE.get(model_name, model_name)
        # If engine_name looks like ACTION*, it's an engine name
        if engine_name.startswith("ACTION"):
            return [_normalize_one_action({"action": model_name})]
        return [_normalize_one_action({"action": model_name})]
    elif isinstance(actions, dict):
        return [_normalize_one_action(actions)]
    elif isinstance(actions, (list, tuple)):
        result = []
        for a in actions:
            if isinstance(a, str):
                model_name = a.upper()
                result.append(_normalize_one_action({"action": model_name}))
            elif isinstance(a, dict):
                result.append(_normalize_one_action(a))
            else:
                result.append({"action": str(a)})
        return result
    else:
        return [{"action": str(actions)}]


def _normalize_one_action(a):
    # Normalize a single action dict.
    result = dict(a)
    # Ensure "action" key exists
    if "action" not in result:
        # Try to infer from other keys
        if "id" in result:
            aid = int(result.pop("id"))
            engine_name = f"ACTION{aid}"
            result["action"] = _ENGINE_TO_MODEL.get(engine_name, engine_name)
        elif "name" in result:
            name = result.pop("name")
            result["action"] = _ENGINE_TO_MODEL.get(name, name)
    action_name = str(result.get("action", "")).upper()
    coordinate_keys = {"row", "col", "x", "y"}
    if action_name in {"MOUSE", "ACTION6"}:
        if "x" in result or "y" in result:
            raise ValueError("MOUSE accepts row/col only; x/y are not supported")
        if "row" not in result or "col" not in result:
            raise ValueError("MOUSE requires both integer row and col")
        row = result["row"]
        col = result["col"]
        if isinstance(row, bool) or not isinstance(row, int):
            raise TypeError("MOUSE row must be an integer (bool is not accepted)")
        if isinstance(col, bool) or not isinstance(col, int):
            raise TypeError("MOUSE col must be an integer (bool is not accepted)")
        frame = runtime_globals.get("current_frame")
        shape = getattr(frame, "shape", (0, 0)) if frame is not None else (0, 0)
        rows = int(shape[0]) if len(shape) >= 1 else 0
        cols = int(shape[1]) if len(shape) >= 2 else 0
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(
                f"MOUSE row/col out of bounds for current frame shape {shape}"
            )
    elif coordinate_keys.intersection(result):
        raise ValueError("Coordinate fields are valid only for MOUSE actions")
    return result


# ── The critical action() function ──

action_results = []


def action(actions):
    # Execute one or more game actions. Sends to host, waits for result.
    # After this returns, current_frame, history, valid_actions etc. are refreshed.
    # Args: str/dict/list. Returns: dict with action result.
    global action_results
    normalized = _normalize_actions(actions)
    _send({"type": "action", "actions": normalized})
    reply = _recv()
    if reply.get("type") == "action_error":
        raise RuntimeError(str(reply.get("error", "action failed")))
    action_result = reply.get("action_result") or {}
    action_results.append(action_result)
    _refresh_state(reply.get("state") or {})
    return action_result


def verify_prediction(prediction, before_frame, after_frame, action_result):
    # Verify a bounded, declarative next-state prediction.
    if not isinstance(prediction, dict) or not prediction:
        return {"matched": False, "mismatch_fields": ["missing_prediction"]}
    allowed_fields = {
        "hypothesis_id",
        "next_ascii",
        "board_changed",
        "terminal",
        "level",
        "valid_actions",
        "must_equal",
        "must_differ",
    }
    unknown_fields = sorted(str(key) for key in prediction if key not in allowed_fields)
    if unknown_fields:
        return {
            "matched": False,
            "mismatch_fields": [
                "invalid_prediction:unknown_fields=" + ",".join(unknown_fields)
            ],
        }
    action_result = dict(action_result) if isinstance(action_result, dict) else {}
    mismatches = []
    effective_constraints = 0
    hypothesis_id = str(prediction.get("hypothesis_id", "")).strip()
    if "next_ascii" in prediction:
        expected_ascii = prediction.get("next_ascii")
        if not isinstance(expected_ascii, str) or not expected_ascii:
            mismatches.append("invalid_prediction:next_ascii")
        elif after_frame is None:
            mismatches.append("next_ascii")
        else:
            effective_constraints += 1
            if expected_ascii != after_frame.ascii:
                mismatches.append("next_ascii")
    if "board_changed" in prediction:
        if not isinstance(prediction["board_changed"], bool):
            mismatches.append("invalid_prediction:board_changed")
        else:
            effective_constraints += 1
        if isinstance(prediction["board_changed"], bool) and (
            prediction["board_changed"] != bool(action_result.get("board_changed"))
        ):
            mismatches.append("board_changed")
    if "level" in prediction:
        expected_level = prediction.get("level")
        if isinstance(expected_level, bool) or not isinstance(expected_level, int):
            mismatches.append("invalid_prediction:level")
        elif after_frame is None:
            mismatches.append("level")
        else:
            effective_constraints += 1
            if expected_level != int(after_frame.level):
                mismatches.append("level")
    if "valid_actions" in prediction:
        expected_actions = prediction.get("valid_actions")
        if not isinstance(expected_actions, (list, tuple)):
            mismatches.append("invalid_prediction:valid_actions")
        elif after_frame is None:
            mismatches.append("valid_actions")
        else:
            effective_constraints += 1
            expected = sorted(str(item) for item in expected_actions)
            actual = sorted(str(item) for item in after_frame.valid_actions)
            if expected != actual:
                mismatches.append("valid_actions")
    terminal = str(prediction.get("terminal", "")).strip().lower()
    if "terminal" in prediction:
        if terminal not in {"none", "game_over", "level_completed", "win", "any"}:
            mismatches.append("invalid_prediction:terminal")
        elif terminal != "any":
            effective_constraints += 1
    if terminal in {"none", "game_over", "level_completed", "win", "any"}:
        if action_result.get("run_complete"):
            actual_terminal = "win"
        elif action_result.get("game_over"):
            actual_terminal = "game_over"
        elif action_result.get("level_completed"):
            actual_terminal = "level_completed"
        else:
            actual_terminal = "none"
        if terminal != "any" and terminal != actual_terminal:
            mismatches.append("terminal")
    for field_name in ("must_equal", "must_differ"):
        if field_name not in prediction:
            continue
        constraints = prediction.get(field_name)
        if not isinstance(constraints, dict) or not constraints:
            mismatches.append(f"invalid_prediction:{field_name}")
            continue
        effective_constraints += 1
        if after_frame is None:
            mismatches.append(field_name)
            continue
        for coordinate, expected in list(constraints.items())[:32]:
            try:
                row_text, col_text = str(coordinate).split(",", 1)
                row, col = int(row_text), int(col_text)
                actual = after_frame._grid[row][col]
                if isinstance(expected, str) and len(expected) == 1 and expected in _COLOR_CHARS:
                    expected = _COLOR_CHARS.index(expected)
                equal = actual == expected
                if (field_name == "must_equal" and not equal) or (
                    field_name == "must_differ" and equal
                ):
                    mismatches.append(f"{field_name}:{row},{col}")
            except Exception:
                mismatches.append(f"{field_name}:{coordinate}")
    if effective_constraints == 0 and not mismatches:
        mismatches.append("invalid_prediction:no_constraints")
    return {
        "matched": not mismatches,
        "mismatch_fields": mismatches,
        "hypothesis_id": hypothesis_id,
    }


def execute_plan(actions, predict_fn=None, checkpoint=4, max_steps=16):
    # Execute a short plan one real action at a time and verify every prediction.
    normalized = _normalize_actions(actions)
    checkpoint = max(1, min(16, int(checkpoint)))
    max_steps = max(1, min(16, int(max_steps)))
    limit = min(len(normalized), checkpoint, max_steps)
    action_results_for_plan = []
    confirmed_actions = 0
    prediction_mismatch = False
    mismatch_fields = []
    stop_reason = None
    for index in range(limit):
        before_frame = runtime_globals.get("current_frame")
        prediction = None
        if callable(predict_fn):
            prediction = predict_fn(before_frame, normalized[index])
        action_result = action([normalized[index]])
        action_results_for_plan.append(action_result)
        confirmed_now = max(
            0,
            int(action_result.get(
                "executed_count",
                1 if action_result.get("executed") else 0,
            ) or 0),
        )
        if confirmed_now <= 0:
            stop_reason = action_result.get("stop_reason") or "action_rejected"
            break
        confirmed_actions += min(1, confirmed_now)
        after_frame = runtime_globals.get("current_frame")
        if callable(predict_fn):
            verification = verify_prediction(
                prediction,
                before_frame,
                after_frame,
                action_result,
            )
            if not verification["matched"]:
                prediction_mismatch = True
                mismatch_fields = verification["mismatch_fields"]
                stop_reason = "prediction_mismatch"
                break
        if action_result.get("run_complete"):
            stop_reason = "run_complete"
            break
        if action_result.get("game_over"):
            stop_reason = "game_over"
            break
        if action_result.get("level_completed"):
            stop_reason = "level_completed"
            break
        if action_result.get("valid_actions_changed"):
            stop_reason = "valid_actions_changed"
            break
        if action_result.get("error"):
            stop_reason = action_result.get("stop_reason") or "action_error"
            break
        if action_result.get("checkpoint_reached"):
            stop_reason = action_result.get("stop_reason") or "action_checkpoint"
            break
    executed_count = confirmed_actions
    deferred = normalized[confirmed_actions:]
    if stop_reason is None and deferred:
        stop_reason = "plan_checkpoint"
    return {
        "executed_count": executed_count,
        "requested_count": len(normalized),
        "deferred_count": len(deferred),
        "deferred_actions": deferred,
        "prediction_mismatch": prediction_mismatch,
        "mismatch_fields": mismatch_fields,
        "checkpoint_reached": bool(deferred) or any(
            bool(item.get("checkpoint_reached"))
            for item in action_results_for_plan
            if isinstance(item, dict)
        ),
        "stop_reason": stop_reason,
        "action_results": action_results_for_plan,
    }


def verify_world_model(predict_fn, cases=None, max_cases=24):
    # Replay recent factual transitions against a short predictor.
    if not callable(predict_fn):
        return {"checked": 0, "matched": 0, "mismatches": ["predict_fn_not_callable"]}
    source = list(cases) if cases is not None else list(runtime_globals.get("transitions", []))
    checked = 0
    matched = 0
    mismatches = []
    for transition in source[-max(1, min(24, int(max_cases))):]:
        if not isinstance(transition, TransitionView):
            continue
        prediction = predict_fn(transition.before_frame, transition.action)
        verification = verify_prediction(
            prediction,
            transition.before_frame,
            transition.after_frame,
            transition.result,
        )
        checked += 1
        if verification["matched"]:
            matched += 1
        else:
            mismatches.append({
                "action": transition.action,
                "fields": verification["mismatch_fields"],
            })
    return {"checked": checked, "matched": matched, "mismatches": mismatches}


# ── Main loop ──

def main():
    global runtime_globals, action_results

    # Receive initial message from host
    initial = _recv()
    code = initial.get("code", "")
    state_payload = initial.get("state") or {}

    # Set up runtime globals
    safe_builtins = {name: getattr(builtins, name) for name in _SAFE_BUILTINS}
    safe_builtins["__import__"] = _safe_import
    runtime_globals = {
        "__builtins__": safe_builtins,
        "current_frame": None,
        "previous_frame": None,
        "history": [],
        "transitions": [],
        "last_transition": None,
        "valid_actions": [],
        "last_action_result": {},
        "last_action": None,
        "last_action_frame": None,
        "result": None,
        "action": action,
        "execute_plan": execute_plan,
        "verify_prediction": verify_prediction,
        "verify_world_model": verify_world_model,
        "format_grid_ascii": format_grid_ascii,
        "segment_layer": segment_layer,
        "ARC_COLOR_CHARS": _COLOR_CHARS,
    }

    # Pre-import safe modules
    for mod_name in sorted(_SAFE_MODULES):
        try:
            runtime_globals[mod_name] = __import__(mod_name)
        except ImportError:
            pass

    # Refresh initial state
    _refresh_state(state_payload)

    # Execute user code
    stdout_capture = io.StringIO()
    error = None
    try:
        compiled = compile(code, "<python_tool>", "exec")
        with contextlib.redirect_stdout(stdout_capture):
            exec(compiled, runtime_globals, runtime_globals)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        tb_str = _traceback.format_exc()
        # Include last few lines of traceback
        tb_lines = tb_str.strip().split(chr(10))
        if len(tb_lines) > 6:
            error += chr(10) + chr(10).join(tb_lines[-4:])

    # Send final result
    _send({
        "type": "final",
        "stdout": stdout_capture.getvalue()[:8000],
        "result": runtime_globals.get("result"),
        "action_results": action_results,
        "error": error,
    })


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as _e:
        # Catch-all: ensure any uncaught exception is reported to host
        try:
            _REAL_STDOUT.write(json.dumps({
                "type": "fatal_error",
                "error": f"{type(_e).__name__}: {_e}",
                "traceback": _traceback.format_exc()[:2000],
            }) + "\n")
            _REAL_STDOUT.flush()
        except Exception:
            pass
        sys.exit(1)
""")


# ===========================================================================
# 5. SANDBOX RUNNER (host-side)
# ===========================================================================

@dataclass
class SandboxResult:
    """Result from sandboxed Python code execution."""
    success: bool
    output: str
    error: Optional[str]
    action_results: list
    result: Any = None
    elapsed: float = 0.0
    host_action_trace: list = field(default_factory=list)


_SANDBOX_BOOTSTRAP_PATH = None
_SANDBOX_BOOTSTRAP_PATH_LOCK = threading.Lock()


def _sandbox_bootstrap_path() -> str:
    """Materialize the trusted bootstrap once, avoiding OS command-line limits."""
    global _SANDBOX_BOOTSTRAP_PATH
    expected_hash = hashlib.sha256(_SANDBOX_BOOTSTRAP.encode("utf-8")).hexdigest()
    with _SANDBOX_BOOTSTRAP_PATH_LOCK:
        if _SANDBOX_BOOTSTRAP_PATH and os.path.isfile(_SANDBOX_BOOTSTRAP_PATH):
            try:
                with open(_SANDBOX_BOOTSTRAP_PATH, "rb") as handle:
                    if hashlib.sha256(handle.read()).hexdigest() == expected_hash:
                        return _SANDBOX_BOOTSTRAP_PATH
            except OSError:
                pass
        path = os.path.join(tempfile.gettempdir(), f"arc3_sandbox_{expected_hash[:16]}.py")
        needs_write = True
        if os.path.isfile(path):
            try:
                with open(path, "rb") as handle:
                    needs_write = hashlib.sha256(handle.read()).hexdigest() != expected_hash
            except OSError:
                needs_write = True
        if needs_write:
            temporary = path + f".{os.getpid()}.{threading.get_ident()}.tmp"
            with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(_SANDBOX_BOOTSTRAP)
            os.replace(temporary, path)
        _SANDBOX_BOOTSTRAP_PATH = path
        return path


def run_sandboxed_python(
    code: str,
    timeout_seconds: int = 30,
    initial_state: dict = None,
    action_handler: Callable = None,
) -> SandboxResult:
    """Execute Python code in a subprocess sandbox with real-time action callback.

    Protocol:
        1. Host spawns the content-addressed trusted bootstrap with `python -I -S`.
        2. Host sends initial JSON: {"code": ..., "state": ...}
        3. Sandbox executes code; when action() is called:
           a. Sandbox sends {"type": "action", "actions": [...]} via stdout
           b. Host calls action_handler(actions) → gets result
           c. Host sends {"type": "action_result", "action_result": ..., "state": ...}
        4. Sandbox sends {"type": "final", ...} when done
        5. Sandbox sends {"type": "error", ...} on exception

    Args:
        code: Python code to execute in sandbox.
        timeout_seconds: Wall-clock timeout for the sandbox process.
        initial_state: Dict with current_frame, history, valid_actions, etc.
        action_handler: Callable(actions_list) → dict with action_result + state.

    Returns:
        SandboxResult with output, errors, and action results.
    """
    initial_state = initial_state or {}
    t0 = time.time()

    try:
        # Isolated mode and -S keep user/site packages and .pth files out of the
        # process. The bootstrap is self-contained, matching Tufa's sandbox.
        sandbox_env = {
            k: v for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME")
        }
        sandbox_env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", _sandbox_bootstrap_path()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=sandbox_env,
        )
    except Exception as e:
        return SandboxResult(False, "", f"Failed to start sandbox: {e}", [], elapsed=time.time() - t0)

    def _write_json(obj):
        data = json.dumps(obj, separators=(',', ':')).encode() + b'\n'
        proc.stdin.write(data)
        proc.stdin.flush()

    def _read_json():
        line = proc.stdout.readline()
        if not line:
            # Capture stderr for diagnostics before raising
            stderr_output = ""
            exit_code = None
            try:
                proc.stdin.close()  # Signal no more input
                # Wait briefly for process to exit and capture stderr
                try:
                    exit_code = proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    exit_code = proc.wait(timeout=2)
                stderr_bytes = proc.stderr.read()
                stderr_output = stderr_bytes.decode(errors='replace')[:2000] if stderr_bytes else ""
            except Exception:
                pass
            raise RuntimeError(
                f"Sandbox closed stdout unexpectedly. "
                f"exit_code={exit_code}, stderr: {stderr_output}"
            )
        return json.loads(line.decode().strip())

    # ── Startup handshake ──
    # Wait for sandbox to send "READY" signal confirming it's alive
    try:
        ready_line = proc.stdout.readline()
        if not ready_line:
            # Sandbox died before sending READY
            stderr_output = ""
            exit_code = None
            try:
                exit_code = proc.wait(timeout=3)
                stderr_bytes = proc.stderr.read()
                stderr_output = stderr_bytes.decode(errors='replace')[:2000] if stderr_bytes else ""
            except Exception:
                pass
            return SandboxResult(
                False, "",
                f"Sandbox failed to start (no READY signal). "
                f"exit_code={exit_code}, stderr: {stderr_output}",
                [], elapsed=time.time() - t0,
            )
        ready_text = ready_line.decode().strip()
        if ready_text != "READY":
            return SandboxResult(
                False, "",
                f"Sandbox sent unexpected startup signal: {ready_text[:200]}",
                [], elapsed=time.time() - t0,
            )
    except Exception as e:
        proc.kill()
        return SandboxResult(False, "", f"Sandbox handshake failed: {e}", [], elapsed=time.time() - t0)

    # Send initial message
    try:
        _write_json({"code": code, "state": initial_state})
    except Exception as e:
        proc.kill()
        return SandboxResult(False, "", f"Failed to send to sandbox: {e}", [], elapsed=time.time() - t0)

    # Read loop: process action requests and wait for final result
    output = ""
    error = None
    action_results = []
    result_val = None

    # Timeout via threading (Windows has no SIGALRM)
    timed_out = False
    timeout_cancel = threading.Event()

    def _timeout_watcher():
        nonlocal timed_out
        if timeout_cancel.wait(timeout_seconds):
            return
        timed_out = True
        try:
            proc.kill()
        except Exception:
            pass

    timeout_thread = threading.Thread(target=_timeout_watcher, daemon=True)
    timeout_thread.start()

    try:
        while True:
            try:
                msg = _read_json()
            except RuntimeError as e:
                if timed_out:
                    error = f"Sandbox timeout after {timeout_seconds}s"
                else:
                    error = str(e)
                break

            msg_type = msg.get("type")

            if msg_type == "action":
                # Sandbox called action() — invoke the host callback
                if action_handler is None:
                    _write_json({
                        "type": "action_error",
                        "error": "No action handler configured",
                    })
                    continue
                try:
                    handler_result = action_handler(msg.get("actions", []))
                    if not isinstance(handler_result, dict):
                        raise TypeError("Action handler must return a dict")
                    raw_action_result = handler_result.get("action_result") or {}
                    if isinstance(raw_action_result, dict):
                        action_results.append(dict(raw_action_result))
                    _write_json(handler_result)
                except Exception as e:
                    _write_json({
                        "type": "action_error",
                        "error": f"Action handler error: {e}",
                    })

            elif msg_type == "final":
                output = msg.get("stdout", "")
                error = msg.get("error")
                result_val = msg.get("result")
                break

            elif msg_type == "error":
                output = msg.get("stdout", "")
                error = msg.get("error", "Unknown sandbox error")
                break

            elif msg_type == "fatal_error":
                error = f"Sandbox fatal error: {msg.get('error', 'unknown')}"
                tb = msg.get("traceback", "")
                if tb:
                    error += f"\n{tb}"
                break

            else:
                # Unknown message type — ignore
                pass

    except Exception as e:
        if not error:
            error = f"Sandbox communication error: {e}"
    finally:
        timeout_cancel.set()
        try:
            proc.kill()
        except Exception:
            pass
        proc.wait(timeout=5)
        timeout_thread.join(timeout=0.1)

    elapsed = time.time() - t0
    return SandboxResult(
        success=error is None,
        output=output,
        error=error,
        action_results=action_results,
        result=result_val,
        elapsed=elapsed,
    )


# ===========================================================================
# 6. LLM INTERFACE (vLLM OpenAI API + transformers fallback)
# ===========================================================================

PYTHON_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "python",
        "description": (
            "Execute Python in the stateful game sandbox for one tool call. "
            "Inspect the documented frame/history objects and call action() to "
            "execute confirmed environment actions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "Python code. Globals: result=None; current_frame with "
                        ".ascii/.step/.level/.shape/.segmentation/.valid_actions; previous_frame; "
                        "history objects with .action/.frame/.result; transitions objects "
                        "with .action/.before_frame/.after_frame/.frame/.result; "
                        "last_transition; last_action; last_action_frame; "
                        "last_action_result; valid_actions; action(actions); "
                        "execute_plan(); verify_prediction(); and verify_world_model(). "
                        "One action list is checkpointed at 16 actions and one Python tool at 32. "
                        "MOUSE requires integer row and col within current_frame.shape."
                    )
                }
            },
            "required": ["code"],
            "additionalProperties": False,
        }
    }
}


class LLMGenerationError(RuntimeError):
    """A model transport or generation failure that should not enter chat history."""

    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = bool(retryable)


def _is_context_length_error(error: Any) -> bool:
    text = str(error or "").lower()
    return any(
        marker in text
        for marker in (
            "maximum context length",
            "context length exceeded",
            "context_length_exceeded",
            "too many tokens",
            "input is too long",
            "prompt is too long",
        )
    )


@dataclass
class LLMConfig:
    """Configuration for LLM loading and inference."""
    model_path: str = ""
    max_output_tokens: int = 4096
    request_timeout: float = 120.0
    temperature: float = 0.6
    top_p: float = 0.95
    context_window: int = 32768
    local_files_only: bool = True
    mode: str = "auto"  # "vllm", "transformers", "auto"
    vllm_base_url: str = "http://127.0.0.1:1234/v1"
    vllm_model_name: str = "vrfai/Qwen3.6-27B-FP8"


@dataclass
class LLMGenerationResult:
    """Typed response boundary shared by every inference backend."""

    content: str = ""
    tool_calls: List[dict] = field(default_factory=list)
    reasoning_content: str = ""
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0


class LLMInterface:
    """Interface to Qwen3.6-27B model via vLLM OpenAI API or transformers fallback.

    In vLLM mode: uses OpenAI-compatible API (via urllib.request) to call a
    separate vLLM server process. Supports native tool calling with structured
    tool_calls in the response.

    In transformers mode (fallback): loads the model locally via transformers
    library with Blackwell CUDA compatibility fallback.

    Prefers vLLM mode when server is available; falls back to transformers
    for local testing.
    """

    def __init__(self, config: LLMConfig = None):
        self.config = config or LLMConfig()
        self.model = None
        self.tokenizer = None
        self.loaded = False
        self.stub_mode = False
        self._load_attempts = 0
        self._generation_count = 0
        self._active_mode: Optional[str] = None  # "vllm" or "transformers", set by detect_mode()
        self._latency_samples = deque(maxlen=2048)
        self._debug_log_path = os.getenv(
            "ARC_DEBUG_LOG",
            "/kaggle/working/debug_model.log"
            if os.name == "posix" and os.path.isdir("/kaggle")
            else "",
        )

    def _debug_log(self, msg: str) -> None:
        logger.info("LLM: %s", msg)
        if self._debug_log_path:
            try:
                with open(self._debug_log_path, "a") as f:
                    f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
            except Exception:
                pass

    def get_latency_samples(self) -> List[float]:
        """Return bounded request-latency samples for run-level diagnostics."""
        return list(self._latency_samples)

    def load(self) -> bool:
        """Load the model (transformers mode) or detect mode (vLLM mode).

        In vLLM mode, this is a no-op — the vLLM server handles model loading.
        In transformers mode, loads the model locally.
        """
        # Auto-detect mode on first load
        if self._active_mode is None:
            self._active_mode = self.detect_mode()

        # vLLM mode: no local loading needed
        if self._active_mode == "vllm":
            self._debug_log("vLLM mode: skipping local model load (server handles inference)")
            self.loaded = True
            self.stub_mode = False
            return True

        # Transformers mode: load locally
        return self._load_transformers()

    def _load_transformers(self) -> bool:
        """Load the Qwen3-Coder-30B-A3B model locally via transformers (BF16 or AWQ)."""
        if self.loaded:
            return True

        self._load_attempts += 1
        self._debug_log(
            f"LOAD START (attempt {self._load_attempts}), "
            f"config.model_path={self.config.model_path!r}, "
            f"ARC_MODEL_PATH={os.getenv('ARC_MODEL_PATH', '')!r}"
        )

        model_path = self._resolve_model_path()
        if model_path is None:
            self._debug_log("RESOLVE FAILED: No model path found, entering stub mode")
            self.stub_mode = True
            return False

        self._debug_log(f"RESOLVE OK: model_path={model_path}")

        # List files in model dir for debugging
        try:
            files = sorted(os.listdir(model_path))
            self._debug_log(f"Model dir files ({len(files)}): {files[:15]}{'...' if len(files) > 15 else ''}")
        except Exception as e:
            self._debug_log(f"Cannot list model dir: {e}")

        # Attempt 1: Normal loading
        self._debug_log("Attempt 1: Normal loading")
        success = self._try_load_model(model_path, force_cpu_offload=False)
        if success:
            self.loaded = True
            self._debug_log(f"LOAD SUCCESS: Model loaded from {model_path}")
            return True

        # Attempt 2: CPU offload fallback
        self._debug_log("Attempt 2: CPU offload fallback for Blackwell")
        success = self._try_load_model(model_path, force_cpu_offload=True)
        if success:
            self.loaded = True
            self._debug_log(f"LOAD SUCCESS (cpu_offload): Model loaded from {model_path}")
            return True

        self._debug_log("LOAD FAILED: All attempts failed, entering stub mode")
        self.stub_mode = True
        return False

    def _resolve_model_path(self) -> Optional[str]:
        """Find the model path, searching common Kaggle locations."""
        path = self.config.model_path
        self._debug_log(f"RESOLVE: config.model_path={path!r}")

        if path and os.path.isdir(path) and self._has_model_files(path):
            return path

        env_path = os.getenv("ARC_MODEL_PATH", "")
        if env_path and env_path != path and os.path.isdir(env_path) and self._has_model_files(env_path):
            self._debug_log(f"RESOLVE: Found model from env: {env_path}")
            return env_path

        kaggle_input = "/kaggle/input"
        if os.path.isdir(kaggle_input):
            self._debug_log(f"RESOLVE: Scanning {kaggle_input} for model files (max_depth=7)...")
            result = self._scan_for_model(kaggle_input, max_depth=7)
            if result:
                self._debug_log(f"RESOLVE: Found model via scan: {result}")
                return result
            self._debug_log("RESOLVE: Scan found nothing")

        self._debug_log("RESOLVE: FAILED")
        return None

    def _scan_for_model(self, root: str, max_depth: int = 7, current_depth: int = 0) -> Optional[str]:
        """Recursively scan for a directory containing model files."""
        if current_depth > max_depth:
            return None
        try:
            entries = os.listdir(root)
        except OSError:
            return None

        if self._has_model_files(root):
            config_path = os.path.join(root, "config.json")
            if os.path.isfile(config_path):
                try:
                    with open(config_path) as f:
                        cfg = json.load(f)
                    model_type = cfg.get("model_type", "")
                    if model_type in ("qwen2", "qwen3_moe", "qwen3", "qwen2_moe", "qwen3_coder", "qwen3_5", "qwen3_5_moe"):
                        self._debug_log(f"Found {model_type} model at {root}")
                        return root
                except Exception:
                    pass
            self._debug_log(f"Found model files at {root}")
            return root

        for entry in entries:
            subpath = os.path.join(root, entry)
            if os.path.isdir(subpath):
                result = self._scan_for_model(subpath, max_depth, current_depth + 1)
                if result:
                    return result

        return None

    @staticmethod
    def _has_model_files(path: str) -> bool:
        """Check if a directory contains model files."""
        try:
            files = os.listdir(path)
        except OSError:
            return False
        if "config.json" not in files:
            return False
        return any(
            f.endswith((".safetensors", ".bin"))
            or f in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
            for f in files
        )

    def _try_load_model(self, model_path: str, force_cpu_offload: bool = False) -> bool:
        """Try to load the model with optional CPU offload."""
        try:
            # Monkey-patch PIL._typing._Ink for Kaggle's older Pillow
            try:
                import PIL._typing as _pil_typing
                if not hasattr(_pil_typing, '_Ink'):
                    _pil_typing._Ink = float
                    self._debug_log("Patched PIL._typing._Ink (Kaggle Pillow compat)")
            except ImportError:
                pass

            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            self._debug_log(f"TRY_LOAD: Loading tokenizer (cpu_offload={force_cpu_offload})")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=self.config.local_files_only,
                trust_remote_code=True,
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self._debug_log("TRY_LOAD: Tokenizer loaded, loading model...")

            # Detect model format
            is_quantized = False
            config_path = os.path.join(model_path, "config.json")
            if os.path.isfile(config_path):
                try:
                    with open(config_path) as f:
                        cfg = json.load(f)
                    if cfg.get("quantization_config"):
                        is_quantized = True
                        self._debug_log(f"Detected quantized model: {cfg['quantization_config'].get('quant_method', '?')}")
                except Exception:
                    pass

            kwargs = {
                "local_files_only": self.config.local_files_only,
                "trust_remote_code": True,
            }

            if force_cpu_offload:
                kwargs["device_map"] = "cpu"
                kwargs["torch_dtype"] = torch.bfloat16
            elif is_quantized:
                kwargs["torch_dtype"] = "auto"
                kwargs["device_map"] = "auto"
            else:
                kwargs["torch_dtype"] = torch.bfloat16
                kwargs["device_map"] = "auto"

            try:
                self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
            except RuntimeError as e:
                if "CUDA" in str(e) and "not supported" in str(e):
                    if not force_cpu_offload:
                        self._debug_log("CUDA error, trying CPU offload")
                        kwargs["device_map"] = "cpu"
                        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
                    else:
                        raise
                else:
                    raise

            if self.model is None:
                return False

            self.model.eval()

            n_params = sum(p.numel() for p in self.model.parameters())
            device = next(self.model.parameters()).device
            dtype = next(self.model.parameters()).dtype
            self._debug_log(f"LOAD SUCCESS: {n_params/1e9:.1f}B params, device={device}, dtype={dtype}")
            return True

        except ImportError as e:
            self._debug_log(f"ImportError: {e}")
            return False
        except Exception as e:
            self._debug_log(f"LOAD FAILED (cpu_offload={force_cpu_offload}): {str(e)[:500]}")
            if self._debug_log_path:
                try:
                    with open(self._debug_log_path, "a") as f:
                        f.write(traceback.format_exc() + "\n")
                except Exception:
                    pass
            self.model = None
            self.tokenizer = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return False

    def detect_mode(self) -> str:
        """Auto-detect whether to use vLLM or transformers."""
        if self.config.mode == "vllm":
            return "vllm"
        if self.config.mode == "transformers":
            return "transformers"
        # Auto mode: try vLLM first
        try:
            req = urllib.request.Request(
                f"{self.config.vllm_base_url}/models",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                models = json.loads(resp.read().decode())
                if models.get("data"):
                    self._debug_log(f"vLLM server detected, using model: {models['data'][0].get('id', 'unknown')}")
                    return "vllm"
        except Exception:
            pass
        self._debug_log("vLLM server not available, falling back to transformers")
        return "transformers"

    def generate_vllm(
        self,
        messages,
        tools=None,
        max_tokens=0,
        temperature=0.6,
        enable_thinking=True,
        request_timeout=None,
    ) -> LLMGenerationResult:
        """Generate via vLLM OpenAI-compatible API.

        Args:
            max_tokens: Maximum output tokens. 0 = server default (unlimited).
                        Tufa uses server default; 2048 was too small because
                        thinking tokens consumed the entire budget.
        """
        input_budget = max(
            1024,
            int(self.config.context_window) - max(0, int(max_tokens or 0)) - 1024,
        )
        messages = _trim_request_messages(messages, input_budget, tools=tools)
        payload = {
            "model": self.config.vllm_model_name,
            "messages": messages,
            "temperature": temperature,
            "top_p": self.config.top_p,
            "top_k": 20,
        }
        seed_value = os.getenv("ARC_LLM_SEED", "").strip()
        if seed_value:
            try:
                payload["seed"] = int(seed_value)
            except ValueError as exc:
                raise RuntimeError("ARC_LLM_SEED must be an integer when set") from exc
        # Only set max_tokens if explicitly non-zero (0 = server default, matching Tufa)
        if max_tokens and max_tokens > 0:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
            # ROOT CAUSE FIX: Use "required" instead of "auto" to force tool calls.
            # With "auto", the Qwen3.6-35B model generates text-only responses 82% of the time.
            # "required" forces the model to call a tool every time, which is what we need
            # since the only tool is "python" and every turn should involve code execution.
            payload["tool_choice"] = "required"
        # Qwen3.6 thinking mode — must match server's --default-chat-template-kwargs
        payload["chat_template_kwargs"] = {
            "enable_thinking": bool(enable_thinking),
            "preserve_thinking": True,
        }

        req = urllib.request.Request(
            f"{self.config.vllm_base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        started_at = time.monotonic()
        timeout = self.config.request_timeout if request_timeout is None else float(request_timeout)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            error_body = ""
            try:
                error_body = e.read().decode()[:500]
            except Exception:
                pass
            raise RuntimeError(f"vLLM HTTP {e.code}: {error_body}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"vLLM connection error: {e.reason}")

        if "choices" not in result or not result["choices"]:
            raise RuntimeError(f"vLLM returned no choices: {str(result)[:200]}")

        choice = result["choices"][0]
        message = choice.get("message", {})
        finish_reason = choice.get("finish_reason", "")
        content = message.get("content", "") or ""

        # Extract reasoning (thinking) tokens — available with --reasoning-parser qwen3
        reasoning = message.get("reasoning_content", "") or message.get("reasoning", "") or ""

        # Extract structured tool calls from vLLM response
        vllm_tool_calls = message.get("tool_calls", [])
        parsed_calls = []
        for tc in vllm_tool_calls:
            func = tc.get("function", {})
            name = func.get("name", "")
            try:
                arguments = json.loads(func.get("arguments", "{}"))
            except json.JSONDecodeError:
                arguments = {}
            parsed_calls.append({
                "id": str(tc.get("id", "")),
                "type": str(tc.get("type", "function")),
                "name": name,
                "arguments": arguments,
            })

        # Log response diagnostics (ROOT CAUSE debugging: know what the model actually generated)
        usage = result.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        self._debug_log(
            f"vLLM response: finish_reason={finish_reason}, "
            f"content_len={len(content)}, reasoning_len={len(reasoning)}, "
            f"tool_calls={len(parsed_calls)}, "
            f"tokens={prompt_tokens}in/{completion_tokens}out"
        )
        if not parsed_calls and not content.strip() and not reasoning.strip():
            self._debug_log(f"WARNING: Completely empty response! finish_reason={finish_reason}")

        return LLMGenerationResult(
            content=content,
            tool_calls=parsed_calls,
            reasoning_content=reasoning,
            finish_reason=str(finish_reason or ""),
            prompt_tokens=int(prompt_tokens or 0),
            completion_tokens=int(completion_tokens or 0),
            elapsed_seconds=time.monotonic() - started_at,
        )

    def generate(
        self,
        messages: List[dict],
        max_tokens: int = None,
        temperature: float = None,
        enable_thinking: bool = True,
        request_timeout: float = None,
    ) -> LLMGenerationResult:
        """Generate a response from the model.

        Returns a typed result containing content, parsed tool calls, reasoning,
        finish reason, token usage, and request latency.
        """
        if self.stub_mode:
            return LLMGenerationResult(
                content=self._stub_generate(messages),
                finish_reason="stub",
            )

        # Auto-detect mode if not yet determined
        if self._active_mode is None:
            self._active_mode = self.detect_mode()

        # vLLM mode
        if self._active_mode == "vllm":
            # max_tokens: 0 = server default (Tufa approach), only override if explicitly > 0
            if max_tokens is None:
                max_tokens = self.config.max_output_tokens  # 0 by default = server default
            temperature = temperature if temperature is not None else self.config.temperature
            self._generation_count += 1

            # Retry logic for vLLM errors (e.g., "System message must be at the beginning")
            max_retries = 2
            for attempt in range(max_retries + 1):
                started_at = time.monotonic()
                try:
                    result = self.generate_vllm(
                        messages,
                        tools=[PYTHON_TOOL_DEFINITION],
                        max_tokens=max_tokens,
                        temperature=temperature,
                        enable_thinking=enable_thinking,
                        request_timeout=request_timeout,
                    )
                    elapsed = time.monotonic() - started_at
                    result.elapsed_seconds = elapsed
                    if _env_flag("ARC_COLLECT_LATENCY", True):
                        self._latency_samples.append(elapsed)
                    logger.info(
                        "LLM (vLLM): Generated response in %.2fs (call=%d, tool_calls=%d)",
                        elapsed, self._generation_count, len(result.tool_calls),
                    )
                    return result
                except Exception as e:
                    elapsed = time.monotonic() - started_at
                    if _env_flag("ARC_COLLECT_LATENCY", True):
                        self._latency_samples.append(elapsed)
                    error_str = str(e)[:500]
                    if attempt < max_retries and "System message" in error_str:
                        # Fix: remove duplicate system messages and retry
                        logger.warning(
                            "LLM (vLLM): Retrying after 'System message' error (attempt=%d/%d)",
                            attempt + 1, max_retries,
                        )
                        # Filter messages to ensure only one system message at position 0
                        non_system = [m for m in messages if m.get("role") != "system"]
                        reduced_messages = (
                            [messages[0]] + non_system
                            if messages and messages[0].get("role") == "system"
                            else non_system
                        )
                        if isinstance(messages, list):
                            messages[:] = reduced_messages
                        else:
                            messages = reduced_messages
                        continue
                    if (
                        attempt < max_retries
                        and _env_flag("ARC_TUFA_HISTORY_TRIM", True)
                        and _is_context_length_error(error_str)
                    ):
                        tools = [PYTHON_TOOL_DEFINITION]
                        estimated_tokens = _estimate_request_tokens(messages, tools=tools)
                        reduced_messages = _trim_request_messages(
                            messages,
                            max(1, estimated_tokens - 4096),
                            tools=tools,
                        )
                        if reduced_messages != messages:
                            logger.warning(
                                "LLM (vLLM): Context overflow; dropped older complete history "
                                "and retrying (attempt=%d/%d, messages=%d->%d)",
                                attempt + 1,
                                max_retries,
                                len(messages),
                                len(reduced_messages),
                            )
                            if isinstance(messages, list):
                                messages[:] = reduced_messages
                            else:
                                messages = reduced_messages
                            continue
                    logger.error("LLM (vLLM): Generation error (final): %s", error_str)
                    # Preserve a typed failure response when explicit abort mode is disabled.
                    if _env_flag("ARC_ABORT_ON_LLM_ERROR", True):
                        raise LLMGenerationError(error_str, retryable=True) from e
                    return LLMGenerationResult(
                        finish_reason="error",
                        elapsed_seconds=elapsed,
                    )

        # Transformers mode
        if not self.loaded:
            if not self.load():
                return LLMGenerationResult(
                    content=self._stub_generate(messages),
                    finish_reason="stub",
                )

        started_at = time.monotonic()
        content = self._generate_transformers(messages, max_tokens, temperature)
        return LLMGenerationResult(
            content=content,
            finish_reason="stop" if content else "error",
            elapsed_seconds=time.monotonic() - started_at,
        )

    def _generate_transformers(
        self,
        messages: List[dict],
        max_tokens: int = None,
        temperature: float = None,
    ) -> str:
        """Generate a response from the model via transformers (local inference)."""
        # For transformers mode, 0 means unlimited — use a large default
        max_tokens = max_tokens or self.config.max_output_tokens or 4096
        temperature = temperature if temperature is not None else self.config.temperature
        self._generation_count += 1

        try:
            import torch

            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.context_window,
            ).to(self.model.device)

            input_len = inputs["input_ids"].shape[1]
            t0 = time.time()

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature if temperature > 0 else None,
                    do_sample=temperature > 0,
                    top_p=self.config.top_p,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )

            elapsed = time.time() - t0
            new_tokens = outputs[0][input_len:]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

            # Strip think tags
            response = re.sub(r'</?think>', '', response).strip()

            out_len = len(new_tokens)
            logger.info(
                "LLM (transformers): Generated %d tokens in %.2fs (%.1f tok/s, call=%d)",
                out_len, elapsed, out_len / max(elapsed, 0.01), self._generation_count,
            )
            return response

        except Exception as e:
            logger.error("LLM (transformers): Generation error: %s", str(e)[:500])
            return self._stub_generate(messages)

    def _stub_generate(self, messages: list) -> str:
        """Fail closed when model inference is unavailable."""
        logger.warning("LLM: Stub mode has no inference; returning no action")
        return ""


# ===========================================================================
# 7. CODE CLEANER + TOOL-CALL PARSER
# ===========================================================================

def _clean_python_code(code: str) -> str:
    """Clean LLM-generated Python code before sandbox execution.

    Handles common LLM code generation mistakes:
    1. Markdown code fences (```python ... ```)
    2. Leading natural language lines (not valid Python)
    3. Trailing natural language after code

    This is a ROOT CAUSE fix: instead of relying on the model to self-correct
    after SyntaxError, we prevent the most common causes of syntax errors.
    """
    if not code or not code.strip():
        return code

    original = code

    # Step 1: Remove markdown code fences
    # Pattern: ```python\n...\n``` or ```\n...\n```
    fence_match = re.search(
        r"```(?:python|py)?\s*\n(.*?)```", code, re.DOTALL
    )
    if fence_match:
        code = fence_match.group(1)

    # Step 2: Strip leading lines that aren't valid Python
    # Common patterns: "Let me analyze...", "I'll inspect...", etc.
    lines = code.split("\n")
    cleaned_lines = []
    found_code_start = False
    for line in lines:
        stripped = line.strip()
        if not found_code_start:
            # Skip empty lines at the start
            if not stripped:
                continue
            # Skip lines that look like natural language (no Python syntax)
            # Heuristic: if line doesn't contain common Python tokens and
            # doesn't start with #, it's likely prose
            python_indicators = (
                "=", "(", ")", "[", "]", "{", "}", ":", ".", ",",
                "import ", "from ", "def ", "class ", "if ", "for ",
                "while ", "return ", "print(", "#", "@", "assert ",
                "with ", "try:", "except", "raise ", "lambda ",
                "True", "False", "None",
            )
            has_python = any(ind in stripped for ind in python_indicators)
            if not has_python:
                # Likely natural language — skip it
                continue
            found_code_start = True
        cleaned_lines.append(line)

    code = "\n".join(cleaned_lines)

    # Step 3: If code is empty after cleaning, return original
    if not code.strip():
        return original

    return code


# ===========================================================================
# 7b. TOOL-CALL PARSER (Qwen3 style + Tufa ▴ prefix)
# ===========================================================================

_TOOL_CALL_RE = re.compile(
    r"<function=(\w+)>(.*?)</function>", re.DOTALL
)
_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
_PARAM_RE = re.compile(
    r"<parameter=(\w+)>(.*?)</parameter>", re.DOTALL
)
# Tufa-style: ▴<function=python>\n<parameter=code>...</parameter>\n</function>
_TUFA_TOOL_CALL_RE = re.compile(
    r"▴\s*<function=(\w+)>(.*?)</function>", re.DOTALL
)
# Markdown code blocks as fallback
_CODE_BLOCK_RE = re.compile(
    r"```(?:python)?\s*\n(.*?)```", re.DOTALL
)


@dataclass
class ToolCall:
    """Parsed tool call from LLM response."""
    name: str
    parameters: Dict[str, str]
    raw: str
    call_id: str = ""
    call_type: str = "function"


def _strip_think_tags(text: str) -> str:
    """Remove think delimiters while retaining recoverable tool markup."""
    return re.sub(r'</?think>', '', text, flags=re.IGNORECASE).strip()


def parse_tool_calls(text: str) -> List[ToolCall]:
    """Parse Qwen3-style or Tufa-style tool calls from LLM output.

    Supports:
        <function=name><parameter=key>value</parameter></function>
        ▴<function=name><parameter=key>value</parameter></function>
        Markdown code blocks (as fallback)
        Bare code (as last resort)
    """
    # First strip think tags
    clean = _strip_think_tags(text)

    calls = []

    if _env_flag("ARC_STRICT_TOOL_RECOVERY", True):
        for match in _TOOL_CALL_BLOCK_RE.finditer(clean):
            func_name = match.group(1).strip()
            params = {
                param.group(1).strip(): param.group(2).strip()
                for param in _PARAM_RE.finditer(match.group(2))
            }
            if func_name and params:
                calls.append(
                    ToolCall(name=func_name, parameters=params, raw=match.group(0))
                )
        return calls

    # Try Tufa-style first (▴ prefix)
    for match in _TUFA_TOOL_CALL_RE.finditer(clean):
        func_name = match.group(1).strip()
        func_body = match.group(2)
        params = {}
        for param_match in _PARAM_RE.finditer(func_body):
            params[param_match.group(1).strip()] = param_match.group(2).strip()
        calls.append(ToolCall(name=func_name, parameters=params, raw=match.group(0)))

    # Try Qwen3-style
    for match in _TOOL_CALL_RE.finditer(clean):
        func_name = match.group(1).strip()
        func_body = match.group(2)
        params = {}
        for param_match in _PARAM_RE.finditer(func_body):
            params[param_match.group(1).strip()] = param_match.group(2).strip()
        # Deduplicate (might match same text as Tufa regex)
        if not any(c.name == func_name and c.parameters == params for c in calls):
            calls.append(ToolCall(name=func_name, parameters=params, raw=match.group(0)))

    # Fallback: markdown code blocks
    if not calls:
        for match in _CODE_BLOCK_RE.finditer(clean):
            code = match.group(1).strip()
            if code and any(kw in code for kw in ["def ", "action(", "import ", "for ", "while "]):
                calls.append(ToolCall(name="python", parameters={"code": code}, raw=match.group(0)))

    # Last resort: entire text looks like code
    if not calls and clean.strip():
        stripped = clean.strip()
        if any(kw in stripped for kw in ["action(", "import ", "for ", "while "]):
            calls.append(ToolCall(name="python", parameters={"code": stripped}, raw=stripped))

    return calls


def recover_tool_calls_from_markup(text: str) -> List[ToolCall]:
    """Recover only explicit Qwen/Tufa function markup, never prose or bare code."""
    clean = _strip_think_tags(text)
    calls = []
    if _env_flag("ARC_STRICT_TOOL_RECOVERY", True):
        for match in _TOOL_CALL_BLOCK_RE.finditer(clean):
            func_name = match.group(1).strip()
            params = {
                parameter.group(1).strip(): parameter.group(2).strip()
                for parameter in _PARAM_RE.finditer(match.group(2))
            }
            if func_name and params:
                calls.append(
                    ToolCall(name=func_name, parameters=params, raw=match.group(0))
                )
        return calls
    for pattern in (_TUFA_TOOL_CALL_RE, _TOOL_CALL_RE):
        for match in pattern.finditer(clean):
            func_name = match.group(1).strip()
            params = {
                p.group(1).strip(): p.group(2).strip()
                for p in _PARAM_RE.finditer(match.group(2))
            }
            if not any(c.name == func_name and c.parameters == params for c in calls):
                calls.append(ToolCall(name=func_name, parameters=params, raw=match.group(0)))
    return calls


def _strip_recovered_tool_markup(text: str) -> str:
    """Remove only explicit markup that is also eligible for tool recovery."""
    cleaned = _TOOL_CALL_BLOCK_RE.sub("", str(text or ""))
    if not _env_flag("ARC_STRICT_TOOL_RECOVERY", True):
        cleaned = _TUFA_TOOL_CALL_RE.sub("", cleaned)
        cleaned = _TOOL_CALL_RE.sub("", cleaned)
    return cleaned.strip()


# ===========================================================================
# 8. PROMPTS (based on Tufa's prompts.py)
# ===========================================================================

SYSTEM_PROMPT = (
    "You are a coding agent solving a grid-based puzzle game.\n"
    "You have native thinking/reasoning capabilities — use them to plan before acting.\n\n"
    "Game overview:\n"
    "- You are solving a multi-level grid puzzle game.\n"
    "- You are called repeatedly over the course of a run. Treat each turn as one observe-plan-act cycle: "
    "re-understand the current state from the newest frame, update your working world model, "
    "choose the next best action or short sequence, execute it, and re-evaluate on the next turn.\n"
    "- Your job is to solve the entire game by clearing every level, not just the current screen.\n"
    "- Levels often build on earlier mechanics, but layouts and interactions can change between levels.\n"
    "- Optimize for as few in-game actions as possible while still being reliable.\n"
    "- When evidence is incomplete, plan one to four actions and re-observe. Extend a sequence only when transitions support it.\n"
    "- Boards are 64x64 color grids rendered with ARC color symbols.\n"
    f"- Color legend: {ARC_COLOR_LEGEND}.\n\n"
    "Visual-game guidance:\n"
    "- Treat each board as a scene with objects, blockers, targets, adjacency, containment, motion, and symmetry.\n"
    "- Game entities are usually rendered as connected multi-tile shapes (2x2, 2x3, 3x3, or larger patterned structures). Sometimes they might be 1x1 tokens.\n"
    "- Some games are logic or layout puzzles with no explicit player avatar. Do not assume a player exists; "
    "the relevant state may be an object, region, cursor, selector, or whole-board configuration.\n"
    "- Background colors are often white or gray/black-ish large regions. Verify background hypotheses by area, stability, and object boundaries rather than assuming them.\n"
    "- A long horizontal or vertical line near an edge is often a timer or remaining-steps bar. "
    "It often shrinks or changes each step. Do not treat it as core gameplay state unless there is concrete evidence.\n"
    "- A common failure mode is mistaking a segmented edge bar for clickable puzzle pieces. "
    "If a repeated strip of small blocks sits flush against a border and actions only change that strip while the interior stays the same, "
    "classify it as HUD/timer state, not as an object to click through segment by segment.\n"
    "- Use coordinates only to target actions or describe local evidence. Do not frame the objective as reaching a specific absolute row or column.\n"
    "- Re-ground on the newest frame after any score increase or abrupt scene change; the returned board may already be the next level.\n"
    "- `WIN` means the whole game is solved. Mid-run level completion appears as a score increase while play continues.\n"
    "- Strategies may transfer loosely across levels, but layouts and mechanics can change. Re-check the new board before repeating a plan.\n"
    "- For `MOUSE`, pass `row` and `col` integer arguments. `row` is vertical position, `col` is horizontal position.\n\n"
    "Runtime variables inside every `python` tool call:\n"
    "- `current_frame` is a lightweight frame view for the latest environment state.\n"
    "- `current_frame` exposes `.ascii`, `.step`, `.level`, `.shape`, `.segmentation`, and read-only `.valid_actions`.\n"
    "- `current_frame.ascii` is a newline-delimited string of the board with letter-coded ARC color symbols.\n"
    "- `current_frame.segmentation` parses the board into objects: `{'nodes': [...], 'adjacency_list': [...]}`.\n"
    "- Each node in segmentation: `id` (top-left ordered index), `color` (char), `hash` (position-independent shape signature — "
    "equal hashes mean the same object regardless of position), `pixels` (cell count), "
    "`boundary` (clockwise outer-perimeter corner points as [row, col]), `children` (ids of enclosed objects), "
    "`bbox` ([min_row, min_col, max_row, max_col]), `center` ([row, col]).\n"
    "- `segmentation['adjacency_list']` is a list of [i, j] node-id pairs whose objects share an edge.\n"
    "- The raw numeric grid is intentionally not exposed. Use `current_frame.segmentation` as your primary view. "
    "Use `current_frame.ascii` only to read small specific regions; do not scan the whole board with it.\n"
    "- `history` is a chronological list of action/frame snapshots. Each entry has `.action`, `.frame`, and its factual `.result`.\n"
    "- Important: `history[-1].frame` is the SAME latest frame as `current_frame`, NOT the previous frame. "
    "To inspect the state before the latest action, use `previous_frame` or `history[-2].frame`.\n"
    "- `previous_frame` is the frame before the most recent real action, or None.\n"
    "- `transitions` is a chronological list of actual action transitions. Each has `.action`, `.before_frame`, `.after_frame`, `.frame` (alias), `.result`.\n"
    "- `last_transition` is `transitions[-1]` or None. For before/after diffs, compare `.before_frame` to `.after_frame`.\n"
    "- `last_action` is the most recent action name/display, or None.\n"
    "- `last_action_frame` is the post-action frame for the last action; it matches current_frame after a real action.\n"
    "- `last_action_result` is the result dict from the most recent `action(...)` call. "
    "It persists across later inspection-only Python calls. Key fields: `board_changed`, `done`, `level_completed`, "
    "`game_over`, `run_complete`, `reward`, `valid_actions`, `action_name`, `action_data`, "
    "`requested_count`, `executed_count`, `deferred_count`, `deferred_actions`, `checkpoint_reached`, and `prediction_mismatch`.\n"
    "- `valid_actions` is the current list of valid action names (e.g. ['UP', 'DOWN', 'LEFT', 'RIGHT', 'SPACE', 'MOUSE']).\n"
    "- Call `action(actions)` to execute one or more real environment actions.\n"
    "- Pass `action(actions)` a list like `['LEFT']` or `[{'action': 'MOUSE', 'row': 4, 'col': 7}]`.\n"
    "- After `action(actions)` returns, `current_frame`, `previous_frame`, `history`, `transitions`, `valid_actions`, "
    "and `last_action_result` are refreshed before the next Python statement.\n"
    "- You can call `action(...)` multiple times in one Python snippet, but runtime checkpoints cap one list at 16 actions and one tool execution at 32.\n"
    "- `execute_plan(actions, predict_fn=None, checkpoint=4, max_steps=16)` executes one action at a time, verifies optional predictions, and returns exact deferred metadata.\n"
    "- `verify_prediction(prediction, before_frame, after_frame, action_result)` checks bounded next-state invariants without guessing.\n"
    "- `verify_world_model(predict_fn, max_cases=24)` replays recent observed transitions against a short predictor.\n\n"
    "Python tool guidance:\n"
    "- Use `current_frame.segmentation` as your primary view of the board — objects, colors, shapes, containment, adjacency, and cross-frame object hashes.\n"
    "- Use `current_frame.ascii` only to read a small, specific region when segmentation is not enough; never scan the whole board with it.\n"
    "- Every `python` tool call starts fresh. Re-import modules or re-define any custom utility logic you need.\n"
    "- Available imports: bisect, collections, copy, fractions, functools, heapq, itertools, json, math, "
    "operator, random, re, statistics, string.\n"
    "- Always inspect `current_frame`, `history`, and `valid_actions` from Python instead of reasoning from raw board by eye.\n"
    "- For the most recent change, compare `previous_frame` to `current_frame`, or `last_transition.before_frame` to `.after_frame`. "
    "Do NOT compare `current_frame` to `history[-1].frame` (they are the same).\n"
    "- Maintain a compact working world model: what entities exist, what actions do, what the goal likely is, what remains uncertain.\n"
    "- IMPORTANT: When the game involves navigation or when the best action order is unclear, write an explicit search algorithm "
    "(BFS, DFS, beam search, shortest-path, flood fill, or limited action-sequence search).\n"
    "- Optimize for the shortest reliable sequence that advances the current goal. If confidence is low, program a discriminating probe and revise the world model.\n"
    "- Once state variables and action effects are understood, stop probing and search in the inferred state space.\n"
    "- Treat confirmed transition predictions as falsifiable. On any mismatch, stop the plan tail and revise the hypothesis.\n"
    "- Inspect current and history frames from Python instead of describing frames freehand.\n"
    "- Never print or echo full board frames. Return only compact derived summaries (object lists, diffs, coordinates, counts, tiny local crops).\n"
    "- Keep tool-output context minimal and decision-oriented so you can quickly compare before/after state.\n"
    "- A strong default loop: summarize the board → infer desired change → write a small scorer or search → execute best probe with action() → inspect again.\n"
    "- For object tracking, match by color, overlap, bounding box proximity, area change, and edge contact rather than by exact coordinates alone.\n"
    "- After every action, verify whether gameplay objects changed or whether only a timer/progress bar moved. Do not treat HUD-only changes as evidence that the move worked.\n"
    "- Call `action(...)` inside Python rather than returning action text in chat.\n"
    "- `action(...)` accepts an ordered list. Prefer one to four actions; never rely on a list longer than the 16-action checkpoint.\n"
    "- If an action result reports `game_over`, `run_complete`, `level_completed`, or `done`, stop acting immediately and re-ground on the next turn.\n\n"
    "Tool session rules:\n"
    "- You have exactly one tool: `python`.\n"
    "- When calling `python`, emit exactly the tool-call format for this model. "
    "Use only that format; do not add markdown fences, prose wrappers, or alternate tool-call syntax. "
    "Do not quote or place tool-call markup inside explanatory text; when you decide to call the tool, emit the tool call itself.\n"
    "- Start Python code with a compact revised scientist note in valid comment lines when knowledge changes: "
    "`# Confirmed rules:`, `# Hypotheses:`, `# Disconfirmed:`, `# Current goal:`, "
    "`# Plan:`, and `# Cross-level notes:`. "
    "Each confirmed entry must begin with a factual citation like `[LEFT | board_changed=true]` and only restate "
    "that observation; never use always/every/never/safe/guarantee. Put uncited or uncertain claims under "
    "Hypotheses. Use `clear` as a field value to delete stale beliefs; missing labels keep prior values. "
    "These comments persist after old chat history is trimmed; "
    "never include a full board in them.\n"
    "- You can call the `python` tool as many times as you want per step. Investigate until your code has a clear probe or plan.\n"
    "- Inspection-only Python calls are allowed when they produce new, compact evidence needed to avoid a blind action. "
    "Do not repeat an inspection that produced no new information; act as soon as the evidence supports a reliable probe or plan.\n"
    "- Do not ration tool calls when the state is unclear. Spend extra calls to confirm what changed between frames.\n"
    "- Use reasoning efficiently. Once you have enough evidence for the next inspection or action, emit the "
    "complete Python tool call immediately; an unclosed tool call at the response limit cannot be executed.\n"
    "- After `action(...)` returns, the structured runtime state is refreshed before the next Python statement and before the next tool call. "
    "Inspection-only Python calls do not clear `last_action_result`.\n"
    "- Each `python` tool call has a hard time limit of 30 seconds.\n"
    "- Keep code snippets short and purpose-built rather than dumping large frameworks into one call.\n\n"
    "Multimodal context:\n"
    "- User turns include an attached image of the current ARC grid.\n"
    "- The image and `current_frame.ascii`/`current_frame.segmentation` are different representations of the same current frame.\n"
    "- Use the image for holistic visual understanding: spatial relationships, overall layout, color patterns, symmetry, and visual game mechanics.\n"
    "- Use `current_frame.segmentation` for precise programmatic analysis: object properties, adjacency, containment, and cross-frame tracking.\n"
    "- Both representations complement each other — rely on the image for quick visual grounding and segmentation for precise code-driven decisions.\n"
)

_TYPED_MEMORY_SYSTEM_RE = re.compile(
    r"- Start Python code with a compact revised scientist note.*?"
    r"never include a full board in them\.\n",
    re.DOTALL,
)


def _system_prompt_for_request() -> str:
    if _typed_world_model_enabled():
        return SYSTEM_PROMPT
    return _TYPED_MEMORY_SYSTEM_RE.sub("", SYSTEM_PROMPT)


LEGACY_FOLLOWUP_PROMPT = (
    "You MUST use the `python` tool now. Your code MUST end with a call to `action(actions)`. "
    "Step 1: Inspect `current_frame.segmentation` and `valid_actions`. "
    "Step 2: Choose the best action from `valid_actions`. "
    "Step 3: Call `action([chosen_action])` — this is MANDATORY, not optional. "
    "Example: `action(['RIGHT'])` or `action([{'action': 'MOUSE', 'row': 5, 'col': 10}])`. "
    "If uncertain, pick the most promising valid action and execute it. "
    "Do NOT just inspect — you MUST call action() at the end of your code."
)

FOLLOWUP_PROMPT = (
    "Use the `python` tool now. Inspect `current_frame.segmentation`, recent transitions, and `valid_actions` "
    "only as needed to resolve a concrete uncertainty. Produce a compact derived summary, then call "
    "`action(actions)` once you can select a defensible probe or plan. Do not repeat an inspection that "
    "already produced the same evidence, and never guess an action merely to satisfy the tool protocol."
)


# ===========================================================================
# 9. CODEGENAGENT CLASS (core rewrite)
# ===========================================================================

MAX_TOOL_STEPS = 12
SANDBOX_TIMEOUT = 30
GAME_TIMEOUT = 2700
MAX_OUTPUT_TOKENS = 4096
LENGTH_CONTINUATION_MAX_TOKENS = 1536
LENGTH_CONTINUATION_TIMEOUT = 35.0
LLM_REQUEST_TIMEOUT = 120.0
CONCURRENCY = 16
TOTAL_RUNTIME_SECONDS = 8 * 60 * 60 + 30 * 60

BEHAVIOR_TELEMETRY_KEYS = (
    "actionful_code_executions",
    "same_code_executions",
    "exact_actionful_repeats",
    "replay_observations",
    "eligible_proposals",
    "replan_requests",
    "bypass_executions",
    "contradictory_outcomes",
    "evidence_clears",
)
CONTINUATION_TELEMETRY_KEYS = ("attempts", "successes", "failures", "checkpoints")
MEMORY_TELEMETRY_KEYS = (
    "updates",
    "downgraded_confirmed_rules",
    "saturation_events",
    "resets",
)
EWM_TELEMETRY_KEYS = (
    "transition_edges",
    "ambiguous_edges",
    "sequence_records",
    "blocked_sequences",
    "transition_observations",
    "ambiguity_events",
    "confirmed_predictions",
    "prediction_mismatches",
    "tail_stops",
    "advisories",
)


def _counter_snapshot(counter: dict, keys: tuple) -> dict:
    return {key: int((counter or {}).get(key, 0) or 0) for key in keys}


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _typed_world_model_enabled() -> bool:
    """Use the v17 flag when present, with the v15 name as a compatibility alias."""
    return _env_flag("ARC_TYPED_WORLD_MODEL", True) and _env_flag(
        "ARC_TUFA_WORLD_MODEL",
        True,
    )


def _env_int(name: str, default: int, *, minimum: int = 1, maximum: int = 100000) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = int(default)
    return max(int(minimum), min(int(maximum), value))


def _runtime_deadline(notebook_started_at: float, total_runtime: float, *, now: float = None) -> float:
    """Return an absolute monotonic deadline that includes notebook setup time."""
    current = time.monotonic() if now is None else float(now)
    try:
        started = float(notebook_started_at)
    except (TypeError, ValueError):
        started = current
    if started <= 0 or started > current:
        started = current
    return started + max(1.0, float(total_runtime))


def _submission_finalization_deadline(
    gameplay_deadline: float,
    *,
    grace_seconds: float = 900.0,
) -> float:
    """Bound post-game scorecard/submission work while preserving platform headroom."""
    grace = max(0.0, min(1800.0, float(grace_seconds)))
    return float(gameplay_deadline) + grace


def _effective_game_timeout(
    configured_timeout: float,
    total_runtime: float,
    n_games: int,
    concurrency: int,
) -> float:
    """Allocate one parallel wave per game while respecting the global budget."""
    waves = max(1, math.ceil(max(1, int(n_games)) / max(1, int(concurrency))))
    wave_budget = max(1.0, float(total_runtime)) / waves
    configured = float(configured_timeout)
    return wave_budget if configured <= 0 else min(configured, wave_budget)


def _recent_complete_history(messages: List[dict], max_messages: int = 20) -> List[dict]:
    """Keep a recent suffix that begins at a user-turn boundary."""
    history = [m for m in messages if m.get("role") != "system"]
    start = max(0, len(history) - max(1, int(max_messages)))
    while start < len(history) and history[start].get("role") != "user":
        start += 1
    return history[start:]


def _estimate_tokens(value: Any) -> int:
    try:
        rendered = json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)
    except TypeError:
        rendered = str(value)
    return max(1, (len(rendered) + 2) // 3)


def _estimate_request_tokens(messages: List[dict], tools: Optional[list] = None) -> int:
    payload = {"messages": messages}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "required"
    return _estimate_tokens(payload)


def _trim_request_messages(
    messages: List[dict],
    token_budget: int,
    tools: Optional[list] = None,
) -> List[dict]:
    """Drop oldest complete user turns until the estimated request fits."""
    if not messages:
        return []
    system = messages[0] if messages[0].get("role") == "system" else None
    history = list(messages[1:] if system is not None else messages)
    budget = max(1, int(token_budget))
    while history and _estimate_request_tokens(
        ([system] if system else []) + history,
        tools=tools,
    ) > budget:
        next_user = next(
            (idx for idx in range(1, len(history)) if history[idx].get("role") == "user"),
            None,
        )
        if next_user is not None:
            history = history[next_user:]
            continue

        # A single current user turn can itself contain many Python exchanges.
        # Remove the oldest complete assistant/tool block while retaining the
        # user state and the newest evidence. Never leave an orphan tool result.
        if len(history) <= 1 or history[1].get("role") != "assistant":
            break
        end = 2
        while end < len(history) and history[end].get("role") == "tool":
            end += 1
        del history[1:end]
    return ([system] if system else []) + history


def _persistent_history_messages(
    messages: List[dict],
    *,
    max_assistant_turns: int = 30,
) -> List[dict]:
    """Keep a recent suffix containing complete user/assistant/tool turns."""
    history = [message for message in messages if message.get("role") != "system"]
    if max_assistant_turns <= 0 or not history:
        return []

    kept_reversed = []
    assistant_turns = 0
    for message in reversed(history):
        kept_reversed.append(message)
        if message.get("role") == "assistant":
            assistant_turns += 1
            if assistant_turns >= max_assistant_turns:
                break

    kept = list(reversed(kept_reversed))
    start_index = len(history) - len(kept)
    if kept and kept[0].get("role") != "user" and start_index > 0:
        previous = history[start_index - 1]
        if previous.get("role") == "user":
            kept.insert(0, previous)
    while kept and kept[0].get("role") != "user":
        kept.pop(0)
    return kept


def _competition_operation_mode(operation_mode_cls):
    """Require the SDK's competition scorecard semantics without fallback."""
    if not hasattr(operation_mode_cls, "COMPETITION"):
        raise RuntimeError("Competition rerun requires OperationMode.COMPETITION")
    return operation_mode_cls.COMPETITION


def _competition_rerun_requested(value: str = None) -> bool:
    """Parse Kaggle's rerun marker, rejecting ambiguous non-empty values."""
    raw = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "") if value is None else value
    normalized = str(raw or "").strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"", "false", "0", "no", "off"}:
        return False
    raise RuntimeError(
        "Unrecognized KAGGLE_IS_COMPETITION_RERUN value: " + repr(str(raw))
    )


def _submission_file_signature(path: Any) -> Optional[tuple]:
    """Return a content-bearing signature, or None when the file is absent."""
    file_path = os.fspath(path)
    if not os.path.isfile(file_path):
        return None
    stat = os.stat(file_path)
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return (int(stat.st_size), int(stat.st_mtime_ns), digest.hexdigest())


def _wait_for_submission_file(
    path: Any,
    *,
    previous_signature: Optional[tuple],
    hard_deadline: Optional[float],
    timeout_s: float = 60.0,
    poll_interval: float = 1.0,
    now_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple:
    """Wait until a changed gateway parquet is readable, valid, and stable."""
    started = float(now_fn())
    deadline = started + max(0.0, float(timeout_s))
    if hard_deadline is not None:
        deadline = min(deadline, float(hard_deadline))
    last_validation_error = ""
    while True:
        signature = _submission_file_signature(path)
        if signature is not None and signature != previous_signature:
            try:
                _validate_submission_file(
                    path,
                    previous_signature=previous_signature,
                )
            except RuntimeError as exc:
                last_validation_error = str(exc)[:500]
            else:
                stable_signature = _submission_file_signature(path)
                if stable_signature == signature:
                    return signature
                last_validation_error = "submission changed while it was being validated"
        now = float(now_fn())
        if now >= deadline:
            detail = f": {last_validation_error}" if last_validation_error else ""
            raise RuntimeError(
                "Competition submission file was not generated as a stable valid parquet "
                f"before the deadline{detail}"
            )
        remaining = max(0.0, deadline - now)
        sleep_fn(min(max(0.05, float(poll_interval)), remaining))


def _validate_submission_file(
    path: Any,
    *,
    previous_signature: Optional[tuple] = None,
):
    """Parse and validate the gateway parquet, rejecting stale placeholders."""
    signature = _submission_file_signature(path)
    if signature is None:
        raise RuntimeError("Competition submission file was not generated")
    if previous_signature is not None and signature == previous_signature:
        raise RuntimeError("Competition submission file did not change during this run")

    try:
        import pandas as pd
        frame = pd.read_parquet(os.fspath(path))
    except Exception as exc:
        raise RuntimeError(f"Competition submission parquet is unreadable: {exc}") from exc

    required = ["row_id", "game_id", "end_of_game", "score"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise RuntimeError(
            "Competition submission is missing required columns: " + ", ".join(missing)
        )
    if frame.empty:
        raise RuntimeError("Competition submission file is empty")
    for column in ("row_id", "game_id"):
        values = frame[column]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            raise RuntimeError(f"Competition submission contains an empty {column}")
    from pandas.api.types import is_bool_dtype, is_numeric_dtype

    if not is_bool_dtype(frame["end_of_game"].dtype):
        raise RuntimeError("Competition submission end_of_game must be boolean")
    score_dtype = frame["score"].dtype
    if not is_numeric_dtype(score_dtype) or is_bool_dtype(score_dtype):
        raise RuntimeError("Competition submission score must be numeric")
    try:
        finite_scores = all(math.isfinite(float(value)) for value in frame["score"])
    except (TypeError, ValueError, OverflowError):
        finite_scores = False
    if not finite_scores:
        raise RuntimeError("Competition submission score must contain only finite values")

    if len(frame) == 1:
        row = frame.iloc[0]
        try:
            placeholder_score = float(row["score"]) == 1.0
        except (TypeError, ValueError):
            placeholder_score = False
        is_placeholder = (
            str(row["row_id"]) == "1_0"
            and str(row["game_id"]) == "1"
            and bool(row["end_of_game"])
            and placeholder_score
        )
        if is_placeholder:
            raise RuntimeError("Competition submission still contains the starter placeholder row")
    return frame
TEMPERATURE = 0.6
CONTEXT_WINDOW = 32768


WORLD_MODEL_FIELDS = (
    "confirmed_rules",
    "hypotheses",
    "disconfirmed",
    "current_goal",
    "current_plan",
    "cross_level_notes",
)
WORLD_MODEL_FIELD_MAX_CHARS = 600
_CONFIRMED_RULE_CITATION_RE = re.compile(
    r"\[\s*([^\[\]\n|]+?)\s*\|\s*([^\[\]\n]+?)\s*\]"
)
_CONFIRMED_RULE_BOOLEAN_FIELDS = {
    "executed",
    "board_changed",
    "valid_actions_changed",
    "level_completed",
    "game_over",
    "run_complete",
}
_CONFIRMED_RULE_INTEGER_FIELDS = {"step", "level"}
_CONFIRMED_RULE_EFFECT_FIELDS = {
    "board_changed",
    "valid_actions_changed",
    "level_completed",
    "game_over",
    "run_complete",
}
_CONFIRMED_RULE_OVERCLAIM_RE = re.compile(
    r"\b(always|every|never|safe|guarantee(?:d|s)?|all\s+levels?)\b",
    re.IGNORECASE,
)
_CONFIRMED_RULE_ACTION_RE = re.compile(
    r"(?<![A-Z0-9_])(ACTION[1-6]|UP|DOWN|LEFT|RIGHT|SPACE|MOUSE|RESET)(?![A-Z0-9_])",
    re.IGNORECASE,
)
_WORLD_MODEL_TOMBSTONES = {"", "clear", "none", "n/a", "na", "null"}


def _normalize_summary_text(value: Any, *, max_chars: int = WORLD_MODEL_FIELD_MAX_CHARS) -> str:
    text = " ".join(str(value or "").split())
    text = re.sub(
        r"<tool_call>.*?</tool_call>|<function=\w+>.*?</function>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def _extract_labeled_blocks(content: str, labels: list) -> dict:
    normalized_labels = {label.lower(): label for label in labels}
    targets = tuple(f"{label.lower()}:" for label in labels)
    extracted = {label: [] for label in labels}
    current_label = None

    for raw_line in str(content or "").splitlines():
        stripped = raw_line.strip()
        candidate = stripped
        while candidate.startswith(("-", "*")):
            candidate = candidate[1:].lstrip()
        lowered = candidate.lower()

        matched_label = None
        inline_value = ""
        for target in targets:
            if lowered.startswith(target):
                matched_label = normalized_labels[target[:-1]]
                inline_value = candidate[len(target):].strip()
                break

        if matched_label is not None:
            current_label = matched_label
            if inline_value:
                extracted[current_label].append(inline_value)
            continue

        if current_label is not None and stripped:
            extracted[current_label].append(stripped)

    return {
        label: _normalize_summary_text("\n".join(lines))
        for label, lines in extracted.items()
        if "\n".join(lines).strip()
    }


def _extract_scientist_note(content: str) -> dict:
    if not str(content or "").strip():
        return {}
    extracted = _extract_labeled_blocks(
        content,
        [
            "Confirmed rules",
            "Hypotheses",
            "Disconfirmed",
            "Current goal",
            "World model",
            "Goal model",
            "Action model",
            "Recent findings",
            "Open questions",
            "Plan",
            "Cross-level notes",
            "Hypothesis",
            "History check",
            "Next test",
        ],
    )
    result = {
        "confirmed_rules": (
            extracted.get("Confirmed rules", "")
            or extracted.get("Action model", "")
            or extracted.get("World model", "")
        ),
        "hypotheses": (
            extracted.get("Hypotheses", "")
            or extracted.get("Hypothesis", "")
            or extracted.get("Open questions", "")
        ),
        "disconfirmed": (
            extracted.get("Disconfirmed", "")
            or extracted.get("Recent findings", "")
            or extracted.get("History check", "")
        ),
        "current_goal": extracted.get("Current goal", "") or extracted.get("Goal model", ""),
        "current_plan": extracted.get("Plan", ""),
        "cross_level_notes": extracted.get("Cross-level notes", ""),
    }
    if not result["current_plan"]:
        result["current_plan"] = extracted.get("Next test", "")
    return {key: value for key, value in result.items() if value}


def _extract_scientist_note_from_code(code: str) -> dict:
    """Read memory only from the leading contiguous Python comment block."""
    comment_lines = []
    started = False
    for raw_line in str(code or "").splitlines():
        stripped = raw_line.lstrip()
        if not started and not stripped:
            continue
        if stripped.startswith("#"):
            started = True
            comment_lines.append(stripped[1:].lstrip())
            continue
        break
    return _extract_scientist_note("\n".join(comment_lines))


def _empty_world_model() -> dict:
    """Return Tufa's per-game persistent scientist state."""
    return {field: "" for field in WORLD_MODEL_FIELDS}


def _merge_summary_text(*values: Any) -> str:
    parts = []
    for value in values:
        normalized = _normalize_summary_text(value)
        if normalized and normalized not in parts:
            parts.append(normalized)
    return _normalize_summary_text(" | ".join(parts))


def _is_world_model_tombstone(value: Any) -> bool:
    return " ".join(str(value or "").split()).strip().lower() in _WORLD_MODEL_TOMBSTONES


def _normalized_citation_action(value: Any) -> str:
    action = re.sub(r"\s+", "", str(value or "")).upper()
    if re.fullmatch(r"ACTION\d+", action) or action == "RESET":
        action = to_model_action(action).upper()
    return action


def _transition_facts(history: list, index: int) -> dict:
    entry = history[index]
    previous = history[index - 1] if index > 0 else {}
    result = dict(entry.get("result") or {})

    def factual_bool(field_name: str, derived: bool = False) -> bool:
        if field_name in result:
            return bool(result.get(field_name))
        return bool(derived)

    return {
        "executed": factual_bool("executed", str(entry.get("action", "")).lower() != "init"),
        "board_changed": factual_bool(
            "board_changed",
            (previous.get("grid") or []) != (entry.get("grid") or []),
        ),
        "valid_actions_changed": factual_bool(
            "valid_actions_changed",
            sorted(normalize_valid_actions(previous.get("valid_actions") or []))
            != sorted(normalize_valid_actions(entry.get("valid_actions") or [])),
        ),
        "level_completed": factual_bool(
            "level_completed",
            int(entry.get("level", 1) or 1) > int(previous.get("level", 1) or 1),
        ),
        "game_over": factual_bool("game_over"),
        "run_complete": factual_bool("run_complete"),
        "step": int(entry.get("step", 0) or 0),
        "level": int(entry.get("level", 1) or 1),
    }


def _parse_citation_constraints(value: str) -> Optional[dict]:
    constraints = {}
    for raw_constraint in re.split(r"[,;]", str(value or "")):
        if "=" not in raw_constraint:
            return None
        field_name, raw_value = raw_constraint.split("=", 1)
        field_name = field_name.strip().lower()
        raw_value = raw_value.strip().lower()
        if field_name in _CONFIRMED_RULE_BOOLEAN_FIELDS:
            if raw_value not in {"true", "false"}:
                return None
            constraints[field_name] = raw_value == "true"
        elif field_name in _CONFIRMED_RULE_INTEGER_FIELDS:
            try:
                constraints[field_name] = int(raw_value)
            except (TypeError, ValueError):
                return None
        else:
            return None
    return constraints or None


def _split_confirmed_rule_entries(value: str) -> list:
    entries = []
    current = []
    bracket_depth = 0
    for character in str(value or ""):
        if character == "[":
            bracket_depth += 1
        elif character == "]":
            bracket_depth = max(0, bracket_depth - 1)
        if character == ";" and bracket_depth == 0:
            entry = "".join(current).strip()
            if entry:
                entries.append(entry)
            current = []
        else:
            current.append(character)
    entry = "".join(current).strip()
    if entry:
        entries.append(entry)
    return entries


def _confirmed_rule_is_grounded(value: str, history: list) -> bool:
    entries = _split_confirmed_rule_entries(value)
    if not entries or not isinstance(history, list):
        return False
    for entry in entries:
        citation = _CONFIRMED_RULE_CITATION_RE.match(entry)
        if citation is None:
            return False
        description = entry[citation.end():].strip()
        if (
            not description
            or _CONFIRMED_RULE_CITATION_RE.search(description)
            or "[" in description
            or "]" in description
            or _CONFIRMED_RULE_OVERCLAIM_RE.search(description)
        ):
            return False
        cited_action = _normalized_citation_action(citation.group(1))
        cited_action_name = cited_action.split("(", 1)[0]
        described_actions = {
            _normalized_citation_action(match.group(1)).split("(", 1)[0]
            for match in _CONFIRMED_RULE_ACTION_RE.finditer(description)
        }
        if described_actions != {cited_action_name}:
            return False
        constraints = _parse_citation_constraints(citation.group(2))
        if not cited_action or not constraints:
            return False
        if not any(
            field_name in _CONFIRMED_RULE_EFFECT_FIELDS and expected is True
            for field_name, expected in constraints.items()
        ):
            return False
        matched = False
        for index in range(1, len(history)):
            entry = history[index]
            if not isinstance(entry, dict):
                continue
            if _normalized_citation_action(entry.get("action")) != cited_action:
                continue
            facts = _transition_facts(history, index)
            if all(facts.get(key) == expected for key, expected in constraints.items()):
                matched = True
                break
        if not matched:
            return False
    return True


def visible_state_signature(grid: list, level: int, valid_actions: list) -> str:
    """Hash exact visible state without monotonic runtime metadata."""
    payload = {
        "grid": grid or [],
        "level": int(level or 1),
        "valid_actions": sorted(normalize_valid_actions(valid_actions or [])),
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def canonical_action_signature(action: Any) -> str:
    """Return a stable model-facing signature for one action."""
    if isinstance(action, dict):
        name = str(action.get("action", ""))
        data = {key: value for key, value in action.items() if key != "action"}
        return _format_action_display(name, data)
    return _format_action_display(str(action))


class ExecutableWorldModel:
    """Bounded exact transition graph and per-game outcome ledger."""

    _OUTCOME_FIELDS = (
        "board_changed",
        "valid_actions_changed",
        "level_completed",
        "game_over",
        "run_complete",
    )

    def __init__(self, transition_limit: int = 256, sequence_limit: int = 128):
        self.transition_limit = max(1, min(512, int(transition_limit)))
        self.sequence_limit = max(1, min(256, int(sequence_limit)))
        self._transitions: OrderedDict = OrderedDict()
        self._sequences: OrderedDict = OrderedDict()
        self._recent_events: deque = deque(maxlen=32)
        self._telemetry = Counter()

    @staticmethod
    def _normalized_outcome(post_state: str, outcome: dict) -> dict:
        normalized = {"post_state": str(post_state)}
        for field_name in ExecutableWorldModel._OUTCOME_FIELDS:
            normalized[field_name] = bool((outcome or {}).get(field_name, False))
        return normalized

    @staticmethod
    def _outcome_key(outcome: dict) -> str:
        return json.dumps(outcome, sort_keys=True, separators=(",", ":"))

    def observe_transition(
        self,
        pre_state: str,
        action_signature: str,
        post_state: str,
        outcome: dict,
    ) -> None:
        key = (str(pre_state), str(action_signature))
        self._telemetry["transition_observations"] += 1
        normalized = self._normalized_outcome(post_state, outcome)
        outcome_key = self._outcome_key(normalized)
        bucket = self._transitions.get(key)
        if bucket is None:
            bucket = {"outcomes": OrderedDict(), "ambiguous": False, "observations": 0}
            self._transitions[key] = bucket
        elif outcome_key not in bucket["outcomes"] and bucket["outcomes"]:
            if not bucket.get("ambiguous"):
                self._telemetry["ambiguity_events"] += 1
            bucket["ambiguous"] = True
            self._recent_events.append({
                "type": "prediction_mismatch",
                "action": str(action_signature),
            })
        record = bucket["outcomes"].setdefault(
            outcome_key,
            {"count": 0, "outcome": normalized},
        )
        record["count"] += 1
        bucket["observations"] += 1
        self._transitions.move_to_end(key)
        while len(self._transitions) > self.transition_limit:
            self._transitions.popitem(last=False)

    def predict_transition(self, pre_state: str, action_signature: str) -> Optional[dict]:
        bucket = self._transitions.get((str(pre_state), str(action_signature)))
        if not bucket or bucket.get("ambiguous") or len(bucket["outcomes"]) != 1:
            return None
        record = next(iter(bucket["outcomes"].values()))
        if int(record.get("count", 0)) < 2:
            return None
        self._telemetry["confirmed_predictions"] += 1
        return dict(record["outcome"])

    def transition_is_ambiguous(self, pre_state: str, action_signature: str) -> bool:
        bucket = self._transitions.get((str(pre_state), str(action_signature)))
        return bool(bucket and bucket.get("ambiguous"))

    def record_sequence_outcome(
        self,
        start_state: str,
        actions: list,
        *,
        game_over: bool = False,
        level_progress: bool = False,
        board_changed: bool = False,
        run_complete: bool = False,
        trace: list = None,
    ) -> None:
        key = (str(start_state), tuple(str(action) for action in actions))
        record = self._sequences.get(key)
        if record is None:
            record = {
                "terminal_failures": 0,
                "terminal_traces": Counter(),
                "progress": False,
                "nonterminal": 0,
                "observations": 0,
            }
            self._sequences[key] = record
        record["observations"] += 1
        if level_progress or run_complete:
            record["progress"] = True
        elif game_over:
            record["terminal_failures"] += 1
            trace_key = json.dumps(
                list(trace or []),
                separators=(",", ":"),
                ensure_ascii=True,
                default=str,
            )
            record["terminal_traces"][trace_key] += 1
        else:
            record["nonterminal"] += 1
        self._sequences.move_to_end(key)
        while len(self._sequences) > self.sequence_limit:
            self._sequences.popitem(last=False)

    def should_block_sequence(self, start_state: str, actions: list) -> bool:
        record = self._sequences.get(
            (str(start_state), tuple(str(action) for action in actions))
        )
        return bool(
            record
            and not record["progress"]
            and record["nonterminal"] == 0
            and record["terminal_failures"] >= 2
            and max(record["terminal_traces"].values(), default=0) >= 2
        )

    def context_lines(
        self,
        current_state: str,
        max_entries: int = 6,
        *,
        include_sequences: bool = True,
    ) -> list:
        lines = []
        if include_sequences:
            for (state, actions), record in reversed(self._sequences.items()):
                if state != str(current_state):
                    continue
                action_text = ", ".join(actions)
                if self.should_block_sequence(state, list(actions)):
                    lines.append(
                        f"- Exact sequence [{action_text}] caused the same GAME_OVER twice; "
                        "avoid repeating it unless new evidence indicates the latent situation changed."
                    )
                elif (
                    record["terminal_failures"]
                    and not record["progress"]
                    and record["nonterminal"] == 0
                ):
                    lines.append(
                        f"- Exact sequence [{action_text}] caused GAME_OVER once; treat it as strong negative evidence."
                    )
                if len(lines) >= max(1, int(max_entries)):
                    break
        if self._recent_events and len(lines) < max_entries:
            event = self._recent_events[-1]
            if event.get("type") == "prediction_mismatch":
                lines.append(
                    f"- A confirmed prediction for {event.get('action')} was falsified; re-plan from observation."
                )
        if lines:
            self._telemetry["advisories"] += len(lines)
        return lines

    def record_prediction_mismatch(self, *, tail_stopped: bool) -> None:
        self._telemetry["prediction_mismatches"] += 1
        if tail_stopped:
            self._telemetry["tail_stops"] += 1

    def stats(self) -> dict:
        return {
            "transition_edges": len(self._transitions),
            "ambiguous_edges": sum(
                1 for value in self._transitions.values() if value.get("ambiguous")
            ),
            "sequence_records": len(self._sequences),
            "blocked_sequences": sum(
                1
                for state, actions in self._sequences
                if self.should_block_sequence(state, list(actions))
            ),
            **{key: int(value) for key, value in self._telemetry.items()},
        }


@dataclass
class AnalyzerTurnResult:
    """Result of one agent analyze() call."""
    step_executed: bool = False
    reasoning: str = ""
    yielded_control: bool = False
    retryable_failure: bool = False


class CodeGenAgent:
    """Code-generation agent for ARC-AGI-3 competition.

    Uses a Qwen3.6-27B model (via vLLM OpenAI API or transformers fallback)
    to generate Python code that analyzes the game board and executes actions
    via a sandbox subprocess with real-time action callback.

    Architecture (based on Tufa's ToolAgent):
        1. System prompt describes the game and tools
        2. User prompt provides current game state
        3. LLM generates tool calls (Python code)
        4. Code executes in sandbox subprocess; action() sends JSON to host
        5. Host executes env.step() via _step_env_callback, returns result
        6. Sandbox refreshes current_frame/history/valid_actions
        7. LLM-generated code can observe action() effects
        8. Results feed back to LLM for next step
        9. Repeats up to MAX_TOOL_STEPS per turn
    """

    def __init__(
        self,
        llm_config: LLMConfig = None,
        max_tool_steps: int = MAX_TOOL_STEPS,
        sandbox_timeout: int = SANDBOX_TIMEOUT,
        game_timeout: int = GAME_TIMEOUT,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        temperature: float = TEMPERATURE,
    ):
        self.llm = LLMInterface(llm_config)
        self.max_tool_steps = max_tool_steps
        self.sandbox_timeout = sandbox_timeout
        self.game_timeout = game_timeout
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

        # Runtime state set per analyze() call
        self._step_env_callback: Optional[Callable] = None
        self._current_valid_actions: List[str] = []
        self._last_step_summary: Optional[dict] = None
        self._last_action_result: Optional[dict] = None
        self._previous_terminal_result: Optional[dict] = None
        self._pending_terminal_result: Optional[dict] = None
        self._summarized_knowledge: dict = _empty_world_model()
        self._history_messages: List[dict] = []
        self._failed_code_evidence: OrderedDict = OrderedDict()
        self._actionful_replay_evidence: OrderedDict = OrderedDict()
        self._actionful_replan_bypass: Optional[tuple] = None
        self._active_visible_state: str = ""
        self._behavior_telemetry = Counter()
        self._continuation_telemetry = Counter()
        self._memory_telemetry = Counter()
        self._stop_reason_counts = Counter()
        self._executable_world_model = ExecutableWorldModel(
            transition_limit=_env_int("ARC_EWM_TRANSITION_LIMIT", 256, maximum=512),
            sequence_limit=_env_int("ARC_EWM_SEQUENCE_LIMIT", 128, maximum=256),
        )

        # Per-game state
        self.game_id: str = ""
        self.levels_completed: int = 0
        self.current_level: int = 1
        self.actions_taken: int = 0
        self.frame_history: List[list] = []
        self._runtime_history: List[dict] = []

        # Statistics
        self._total_llm_calls: int = 0
        self._total_sandbox_calls: int = 0
        self._total_actions: int = 0
        self._total_games: int = 0
        self._games_completed: int = 0

        logger.info(
            "CodeGenAgent v17 initialized: max_steps=%d, sandbox_timeout=%ds, "
            "game_timeout=%ds, max_tokens=%d, temp=%.2f",
            max_tool_steps, sandbox_timeout, game_timeout,
            max_output_tokens, temperature,
        )

    def reset_game(self, game_id: str) -> None:
        """Reset agent state for a new game."""
        self.game_id = game_id
        self.levels_completed = 0
        self.current_level = 1
        self.actions_taken = 0
        self.frame_history = []
        self._runtime_history = []
        self._history_messages = []
        self._summarized_knowledge = _empty_world_model()
        self._failed_code_evidence.clear()
        self._actionful_replay_evidence.clear()
        self._actionful_replan_bypass = None
        self._active_visible_state = ""
        self._behavior_telemetry.clear()
        self._continuation_telemetry.clear()
        self._memory_telemetry.clear()
        self._stop_reason_counts.clear()
        self._executable_world_model = ExecutableWorldModel(
            transition_limit=_env_int("ARC_EWM_TRANSITION_LIMIT", 256, maximum=512),
            sequence_limit=_env_int("ARC_EWM_SEQUENCE_LIMIT", 128, maximum=256),
        )
        self._last_step_summary = None
        self._last_action_result = None
        self._previous_terminal_result = None
        self._pending_terminal_result = None
        self._total_games += 1
        self._log_memory_telemetry("reset", reset_reason="new_game")
        logger.info("Agent reset for game: %s", game_id)

    def _log_memory_telemetry(
        self,
        event: str,
        *,
        updated_fields: List[str] = None,
        reset_reason: str = "",
    ) -> None:
        if not hasattr(self, "_memory_telemetry"):
            return
        self._memory_telemetry["resets" if event == "reset" else "updates"] += 1
        if updated_fields and "confirmed_rules_downgraded_to_hypotheses" in updated_fields:
            self._memory_telemetry["downgraded_confirmed_rules"] += 1
        if not _env_flag("ARC_MEMORY_TELEMETRY", True):
            return
        normalized = {
            key: _normalize_summary_text(self._summarized_knowledge.get(key, ""))
            for key in WORLD_MODEL_FIELDS
            if _normalize_summary_text(self._summarized_knowledge.get(key, ""))
        }
        lengths = {key: len(value) for key, value in normalized.items()}
        payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
        memory_hash = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
        logger.info(
            "Agent memory telemetry: game=%s event=%s fields=%s lengths=%s "
            "memory_hash=%s reset_reason=%s",
            str(self.game_id or "none"),
            str(event),
            ",".join(sorted(updated_fields or [])),
            json.dumps(lengths, sort_keys=True, separators=(",", ":")),
            memory_hash,
            str(reset_reason or "none"),
        )

    def _analysis_state_fingerprint(
        self,
        current_grid: list,
        action_num: int,
    ) -> str:
        visible_signature = visible_state_signature(
            current_grid,
            self.current_level,
            self._current_valid_actions,
        )
        payload = f"{visible_signature}:{int(action_num or 0)}"
        return hashlib.sha1(payload.encode("ascii")).hexdigest()

    def _remember_failed_code(self, key: tuple, tool_result: str) -> None:
        if not _env_flag("ARC_PERSISTENT_CODE_EVIDENCE", True):
            return
        try:
            configured_limit = int(os.getenv("ARC_PERSISTENT_EVIDENCE_MAX", "256"))
        except (TypeError, ValueError):
            configured_limit = 256
        limit = min(256, max(1, configured_limit))
        self._failed_code_evidence[key] = str(tool_result or "")[:4000]
        self._failed_code_evidence.move_to_end(key)
        while len(self._failed_code_evidence) > limit:
            self._failed_code_evidence.popitem(last=False)

    def _set_active_visible_state(self, state_signature: str, *, reason: str) -> None:
        state_signature = str(state_signature or "")
        if self._active_visible_state and self._active_visible_state != state_signature:
            if self._actionful_replan_bypass is not None:
                self._behavior_telemetry["evidence_clears"] += 1
            self._actionful_replan_bypass = None
        self._active_visible_state = state_signature

    def _clear_actionful_replan_state(self, *, reason: str) -> None:
        if self._actionful_replan_bypass is not None:
            self._behavior_telemetry["evidence_clears"] += 1
        self._actionful_replan_bypass = None

    @staticmethod
    def _actionful_result_identity(result: SandboxResult) -> Optional[dict]:
        executed_actions = []
        executed_count = 0
        outcomes = []
        for item in result.action_results:
            if not isinstance(item, dict):
                continue
            count = max(
                0,
                int(item.get("executed_count", 1 if item.get("executed") else 0) or 0),
            )
            if count <= 0:
                continue
            executed_count += count
            actions = item.get("executed_actions") or []
            if isinstance(actions, list):
                executed_actions.extend(str(action) for action in actions)
            outcomes.append({
                "executed_count": count,
                "board_changed": bool(item.get("board_changed")),
                "valid_actions_changed": bool(item.get("valid_actions_changed")),
                "level_completed": bool(item.get("level_completed")),
                "game_over": bool(item.get("game_over")),
                "run_complete": bool(item.get("run_complete")),
                "stop_reason": str(item.get("stop_reason") or ""),
            })
        if executed_count <= 0:
            return None
        trace_digest = hashlib.sha1(
            json.dumps(
                result.host_action_trace,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        identity = {
            "sequence": tuple(executed_actions),
            "trace_digest": trace_digest,
            "outcomes": outcomes,
        }
        identity["digest"] = hashlib.sha1(
            json.dumps(
                identity,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        identity["progress"] = any(
            outcome["level_completed"] or outcome["run_complete"]
            for outcome in outcomes
        )
        return identity

    def _observe_actionful_program(self, key: tuple, result: SandboxResult) -> None:
        identity = self._actionful_result_identity(result)
        if identity is None:
            return
        self._behavior_telemetry["actionful_code_executions"] += 1
        self._behavior_telemetry["replay_observations"] += 1
        record = self._actionful_replay_evidence.get(key)
        if identity["progress"]:
            if record is not None:
                del self._actionful_replay_evidence[key]
                self._behavior_telemetry["evidence_clears"] += 1
            if self._actionful_replan_bypass == key:
                self._clear_actionful_replan_state(reason="progress")
            return
        if record is None:
            self._actionful_replay_evidence[key] = {
                "identity_digest": identity["digest"],
                "observations": 1,
                "contradictory": False,
                "replan_issued": False,
            }
        else:
            self._behavior_telemetry["same_code_executions"] += 1
            if record.get("identity_digest") == identity["digest"]:
                record["observations"] = int(record.get("observations", 0)) + 1
                self._behavior_telemetry["exact_actionful_repeats"] += 1
            else:
                if not record.get("contradictory"):
                    self._behavior_telemetry["contradictory_outcomes"] += 1
                record["contradictory"] = True
                if self._actionful_replan_bypass == key:
                    self._clear_actionful_replan_state(reason="contradiction")
            self._actionful_replay_evidence.move_to_end(key)
        while len(self._actionful_replay_evidence) > 128:
            evicted_key, _ = self._actionful_replay_evidence.popitem(last=False)
            if self._actionful_replan_bypass == evicted_key:
                self._clear_actionful_replan_state(reason="eviction")

    def _maybe_request_actionful_replan(self, key: tuple) -> Optional[str]:
        if self._actionful_replan_bypass is not None and self._actionful_replan_bypass != key:
            self._clear_actionful_replan_state(reason="fresh_proposal")
        record = self._actionful_replay_evidence.get(key)
        if (
            not record
            or record.get("contradictory")
            or int(record.get("observations", 0)) < 2
        ):
            return None
        self._behavior_telemetry["eligible_proposals"] += 1
        if self._actionful_replan_bypass == key:
            self._actionful_replan_bypass = None
            self._behavior_telemetry["bypass_executions"] += 1
            return None
        if not _env_flag("ARC_ACTIONFUL_REPLAY_REPLAN", False):
            return None
        if record.get("replan_issued") and self._actionful_replan_bypass != key:
            return None
        if record.get("replan_issued") and self._actionful_replan_bypass == key:
            self._actionful_replan_bypass = None
            self._behavior_telemetry["bypass_executions"] += 1
            return None
        record["replan_issued"] = True
        self._actionful_replan_bypass = key
        self._behavior_telemetry["replan_requests"] += 1
        return (
            "The exact Python program has repeatedly produced the same confirmed "
            "non-progress outcome from the same visible state. No environment action "
            "was executed for this proposal. Re-plan from the current visible evidence "
            "and emit a fresh Python proposal. Do not replay or guess."
        )

    def _update_summarized_knowledge(self, note: dict) -> None:
        if not _typed_world_model_enabled() or not isinstance(note, dict):
            return
        saturation_events = sum(
            1
            for key, value in note.items()
            if key in WORLD_MODEL_FIELDS
            and len(_normalize_summary_text(value, max_chars=0)) > WORLD_MODEL_FIELD_MAX_CHARS
        )
        if saturation_events:
            self._memory_telemetry["saturation_events"] += saturation_events
        updates = {}
        downgraded_rule = ""
        if "confirmed_rules" in note:
            raw_confirmed = note.get("confirmed_rules")
            if _is_world_model_tombstone(raw_confirmed):
                updates["confirmed_rules"] = ""
            else:
                confirmed = _normalize_summary_text(raw_confirmed)
                if _confirmed_rule_is_grounded(confirmed, self._runtime_history):
                    updates["confirmed_rules"] = confirmed
                else:
                    downgraded_rule = confirmed

        for key in WORLD_MODEL_FIELDS:
            if key == "confirmed_rules":
                continue
            if key == "hypotheses" and downgraded_rule:
                if key in note and not _is_world_model_tombstone(note.get(key)):
                    existing_or_new = _normalize_summary_text(note.get(key))
                elif key in note:
                    existing_or_new = ""
                else:
                    existing_or_new = self._summarized_knowledge.get(key, "")
                value = _merge_summary_text(
                    downgraded_rule,
                    existing_or_new,
                )
                updates[key] = value
                continue
            if key not in note:
                continue
            if _is_world_model_tombstone(note.get(key)):
                updates[key] = ""
                continue
            value = _normalize_summary_text(note.get(key, ""))
            if value:
                updates[key] = value

        updated_fields = []
        for key, value in updates.items():
            if self._summarized_knowledge.get(key) != value:
                self._summarized_knowledge[key] = value
                updated_fields.append(key)
        telemetry_fields = list(updated_fields)
        if downgraded_rule:
            telemetry_fields.append("confirmed_rules_downgraded_to_hypotheses")
        if telemetry_fields:
            self._log_memory_telemetry("update", updated_fields=telemetry_fields)

    def _update_summarized_knowledge_from_assistant(self, content: str) -> None:
        self._update_summarized_knowledge(_extract_scientist_note(content))

    def _summarize_step_sequence(self, action_results: list) -> Optional[dict]:
        if not action_results:
            return None
        executed_results = [
            item for item in action_results
            if isinstance(item, dict) and item.get("executed")
        ]
        if not executed_results:
            return None

        total_executed = 0
        executed_actions = []
        for item in executed_results:
            count = item.get("executed_count")
            try:
                parsed_count = int(count) if count is not None else 1
            except (TypeError, ValueError):
                parsed_count = 1
            total_executed += max(1, parsed_count)
            names = item.get("executed_actions")
            if isinstance(names, list):
                executed_actions.extend(
                    str(name).strip() for name in names if str(name).strip()
                )
            else:
                fallback = str(item.get("action_display") or "").strip()
                if fallback:
                    executed_actions.append(fallback)

        last = executed_results[-1]
        try:
            end_action_num = int(last.get("action_num"))
        except (TypeError, ValueError):
            end_action_num = None
        start_action_num = None
        if end_action_num is not None and total_executed > 0:
            start_action_num = max(1, end_action_num - total_executed + 1)

        return {
            "start_action_num": start_action_num,
            "end_action_num": end_action_num,
            "executed_count": total_executed,
            "executed_actions": executed_actions,
            "level": last.get("level"),
            "level_transition": any(bool(item.get("level_completed")) for item in executed_results),
            "run_complete": any(bool(item.get("run_complete")) for item in executed_results),
            "game_over": any(bool(item.get("game_over")) for item in executed_results),
            "board_changed": any(bool(item.get("board_changed")) for item in executed_results),
            "stop_reason": last.get("stop_reason"),
        }

    def _describe_last_outcome(self, summary: Optional[dict]) -> str:
        if not summary:
            return ""
        start = summary.get("start_action_num")
        end = summary.get("end_action_num")
        count = summary.get("executed_count")
        if start is not None and end is not None:
            span = str(start) if start == end else f"{start}-{end}"
            prefix = f"Actions {span} ({count or 0} total)"
        else:
            prefix = f"Last executed sequence ({count or 0} total)"

        level = summary.get("level")
        if summary.get("level_transition"):
            suffix = f" to level {level}" if level is not None else ""
            return f"{prefix} triggered a level transition{suffix}; re-ground on the new scene."
        if summary.get("run_complete"):
            return f"{prefix} completed the run."
        if summary.get("game_over"):
            return f"{prefix} reached GAME_OVER."

        outcome = (
            "produced a board change; verify gameplay objects rather than HUD-only changes."
            if summary.get("board_changed")
            else "did not show a confirmed board change; treat this as weak evidence."
        )
        stop_reason = _normalize_summary_text(summary.get("stop_reason", ""), max_chars=120)
        if stop_reason:
            outcome += f" stop_reason={stop_reason}."
        return f"{prefix} {outcome}"

    def _update_summarized_knowledge_from_step_summary(self) -> None:
        if not _typed_world_model_enabled():
            return
        summary = self._last_step_summary
        if not summary:
            return
        if summary.get("game_over"):
            cleared_fields = []
            for key in ("current_goal", "current_plan"):
                if self._summarized_knowledge.get(key):
                    cleared_fields.append(key)
                self._summarized_knowledge[key] = ""
            self._log_memory_telemetry(
                "reset",
                updated_fields=cleared_fields,
                reset_reason="game_over",
            )
            return
        if summary.get("level_transition") or summary.get("run_complete"):
            cleared_fields = []
            for key in ("hypotheses", "disconfirmed", "current_goal", "current_plan"):
                if self._summarized_knowledge.get(key):
                    cleared_fields.append(key)
                self._summarized_knowledge[key] = ""
            self._log_memory_telemetry(
                "reset",
                updated_fields=cleared_fields,
                reset_reason=("run_complete" if summary.get("run_complete") else "level_transition"),
            )

    def _summarized_knowledge_lines(self) -> list:
        if not _typed_world_model_enabled():
            return []
        entries = [
            ("Confirmed rules", self._summarized_knowledge.get("confirmed_rules", "")),
            ("Hypotheses", self._summarized_knowledge.get("hypotheses", "")),
            ("Disconfirmed", self._summarized_knowledge.get("disconfirmed", "")),
            ("Current goal", self._summarized_knowledge.get("current_goal", "")),
            ("Plan", self._summarized_knowledge.get("current_plan", "")),
            ("Cross-level notes", self._summarized_knowledge.get("cross_level_notes", "")),
        ]
        lines = [f"- {label}: {value}" for label, value in entries if value]
        if not lines:
            return []
        return [
            "=== WORKING WORLD MODEL ===",
            *lines,
            "Revise any item immediately if current evidence contradicts it.",
        ]

    def analyze(
        self,
        state_path: str = "",
        action_num: int = 0,
        valid_actions: list = None,
        step_env: Callable = None,
        current_grid: list = None,
        should_stop: Callable[[], bool] = None,
    ) -> Optional[AnalyzerTurnResult]:
        """One agent analysis turn — corresponds to Tufa's ToolAgent.analyze().

        Args:
            state_path: Path to runtime state JSON file (for reference).
            action_num: Current action number in the game.
            valid_actions: List of valid action names (engine format).
            step_env: Callback to execute env.step(). Signature:
                      step_env(arguments: dict) -> dict
            current_grid: Current game grid (2D list of ints).

        Returns:
            AnalyzerTurnResult with step_executed, reasoning, etc.
        """
        self._step_env_callback = step_env
        if not hasattr(self, "_behavior_telemetry"):
            self._behavior_telemetry = Counter()
            self._continuation_telemetry = Counter()
            self._memory_telemetry = Counter()
            self._stop_reason_counts = Counter()
            self._actionful_replay_evidence = OrderedDict()
            self._actionful_replan_bypass = None
            self._active_visible_state = ""
        self._current_valid_actions = normalize_valid_actions(valid_actions or [])
        current_grid = current_grid or []
        visible_signature = visible_state_signature(
            current_grid,
            self.current_level,
            self._current_valid_actions,
        )
        self._set_active_visible_state(visible_signature, reason="analyze")
        analysis_state_fingerprint = self._analysis_state_fingerprint(
            current_grid,
            action_num,
        )

        # Store frame
        if current_grid and (not self.frame_history or self.frame_history[-1] != current_grid):
            self.frame_history.append(current_grid)
            if len(self.frame_history) > 30:
                self.frame_history.pop(0)

        # Build initial messages
        system_msg = {"role": "system", "content": _system_prompt_for_request()}
        user_msg = self._build_user_message(current_grid)
        previous_history_messages = list(self._history_messages)

        # Start with system + history (filtered) + new user message
        # IMPORTANT: vLLM requires system message to be ONLY at position 0.
        # Filter out any system messages from history to prevent duplicates.
        messages = [system_msg]
        if self._history_messages:
            # Remove any system messages from history (vLLM requirement)
            if _env_flag("ARC_TUFA_HISTORY_TRIM", True):
                filtered_history = _persistent_history_messages(
                    self._history_messages,
                    max_assistant_turns=30,
                )
            else:
                filtered_history = _recent_complete_history(self._history_messages, 20)
            messages.extend(filtered_history)
        messages.append(user_msg)

        step_executed = False
        reasoning = ""
        repeated_no_progress = 0
        previous_no_progress_signature = None
        stop_after_no_progress = False
        native_tool_history = _env_flag("ARC_NATIVE_TOOL_HISTORY", True)
        allow_inspection = _env_flag("ARC_ALLOW_INSPECTION", True)
        preserve_reasoning = _env_flag("ARC_PRESERVE_REASONING_HISTORY", True)
        followup_prompt = FOLLOWUP_PROMPT if allow_inspection else LEGACY_FOLLOWUP_PROMPT

        def append_tool_result(tc: ToolCall, content: str) -> None:
            if native_tool_history and tc.call_id:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.call_id,
                    "content": content,
                })
            else:
                messages.append({"role": "user", "content": content})

        def preserve_continuation_checkpoint(
            primary_generation: LLMGenerationResult,
        ) -> AnalyzerTurnResult:
            self._continuation_telemetry["failures"] += 1
            self._continuation_telemetry["checkpoints"] += 1
            checkpoint_reasoning = _normalize_summary_text(
                primary_generation.reasoning_content or primary_generation.content,
                max_chars=4000,
            )
            if checkpoint_reasoning:
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "reasoning": checkpoint_reasoning,
                })
            self._history_messages = _persistent_history_messages(
                messages,
                max_assistant_turns=30,
            )
            self._step_env_callback = None
            logger.warning(
                "Agent: continuation failed; preserved bounded reasoning checkpoint"
            )
            return AnalyzerTurnResult(
                step_executed=False,
                reasoning=checkpoint_reasoning,
                yielded_control=True,
                retryable_failure=True,
            )

        for turn in range(self.max_tool_steps):
            if should_stop is not None and should_stop():
                logger.info("Agent: stop requested before LLM turn %d", turn + 1)
                break
            logger.info(
                "Agent turn %d/%d (game=%s, action=%d)",
                turn + 1, self.max_tool_steps, self.game_id, action_num,
            )

            if _env_flag("ARC_REQUEST_VISIBLE_HISTORY", True):
                input_budget = max(
                    1024,
                    int(self.llm.config.context_window)
                    - max(0, int(self.max_output_tokens))
                    - 1024,
                )
                messages = _trim_request_messages(
                    messages,
                    input_budget,
                    tools=[PYTHON_TOOL_DEFINITION],
                )

            # Call the model through the typed response boundary.
            self._total_llm_calls += 1
            try:
                generation = self.llm.generate(
                    messages,
                    max_tokens=self.max_output_tokens,
                    temperature=self.temperature,
                    enable_thinking=True,
                )

                primary_has_tool_call = bool(generation.tool_calls)
                if not primary_has_tool_call and generation.content:
                    primary_has_tool_call = bool(parse_tool_calls(generation.content))
                if not primary_has_tool_call and generation.reasoning_content:
                    primary_has_tool_call = bool(
                        recover_tool_calls_from_markup(generation.reasoning_content)
                    )

                if (
                    _env_flag("ARC_LENGTH_CONTINUATION", True)
                    and generation.finish_reason == "length"
                    and not primary_has_tool_call
                ):
                    self._continuation_telemetry["attempts"] += 1
                    logger.info(
                        "Agent: length continuation eligible "
                        "(turn=%d, reasoning_len=%d, content_len=%d, completion_tokens=%d)",
                        turn + 1,
                        len(generation.reasoning_content),
                        len(generation.content),
                        generation.completion_tokens,
                    )
                    if should_stop is not None and should_stop():
                        raise LLMGenerationError(
                            "runtime deadline reached before length continuation",
                            retryable=True,
                        )
                    transient_messages = list(messages)
                    if generation.reasoning_content or generation.content:
                        primary_assistant_message = {
                            "role": "assistant",
                            "content": generation.content or None,
                        }
                        if generation.reasoning_content:
                            primary_assistant_message["reasoning"] = (
                                generation.reasoning_content
                            )
                        transient_messages.append(primary_assistant_message)
                    transient_messages.append({
                        "role": "user",
                        "content": (
                            "Continue from the existing analysis without re-analyzing or "
                            "explaining. Emit exactly one complete python tool call now."
                        ),
                    })
                    continuation_tokens = max(
                        1,
                        int(os.getenv(
                            "ARC_LENGTH_CONTINUATION_MAX_TOKENS",
                            str(LENGTH_CONTINUATION_MAX_TOKENS),
                        )),
                    )
                    continuation_timeout = min(
                        float(self.llm.config.request_timeout),
                        max(
                            1.0,
                            float(os.getenv(
                                "ARC_LENGTH_CONTINUATION_TIMEOUT",
                                str(LENGTH_CONTINUATION_TIMEOUT),
                            )),
                        ),
                    )
                    logger.info(
                        "Agent: length continuation request "
                        "(turn=%d, max_tokens=%d, timeout=%.1f)",
                        turn + 1,
                        continuation_tokens,
                        continuation_timeout,
                    )
                    self._total_llm_calls += 1
                    try:
                        continued = self.llm.generate(
                            transient_messages,
                            max_tokens=continuation_tokens,
                            temperature=self.temperature,
                            enable_thinking=False,
                            request_timeout=continuation_timeout,
                        )
                    except LLMGenerationError:
                        if _env_flag("ARC_CONTINUATION_CHECKPOINT", True):
                            return preserve_continuation_checkpoint(generation)
                        raise
                    continued_has_tool_call = bool(continued.tool_calls)
                    if not continued_has_tool_call and continued.content:
                        continued_has_tool_call = bool(parse_tool_calls(continued.content))
                    if not continued_has_tool_call and continued.reasoning_content:
                        continued_has_tool_call = bool(
                            recover_tool_calls_from_markup(continued.reasoning_content)
                        )
                    logger.info(
                        "Agent: length continuation result "
                        "(turn=%d, finish_reason=%s, tool_calls=%d, "
                        "completion_tokens=%d, elapsed=%.2f)",
                        turn + 1,
                        continued.finish_reason,
                        len(continued.tool_calls),
                        continued.completion_tokens,
                        continued.elapsed_seconds,
                    )
                    if not continued_has_tool_call:
                        if _env_flag("ARC_CONTINUATION_CHECKPOINT", True):
                            return preserve_continuation_checkpoint(generation)
                        raise LLMGenerationError(
                            "length continuation returned no complete python tool call",
                            retryable=True,
                        )
                    self._continuation_telemetry["successes"] += 1
                    if generation.reasoning_content and not continued.reasoning_content:
                        continued.reasoning_content = generation.reasoning_content
                    generation = continued

                response_content = generation.content
                vllm_tool_calls = generation.tool_calls
                response_reasoning = generation.reasoning_content
            except LLMGenerationError as exc:
                logger.warning(
                    "Agent: aborting analyzer turn after LLM failure: %s",
                    str(exc)[:300],
                )
                self._history_messages = previous_history_messages
                self._step_env_callback = None
                return AnalyzerTurnResult(
                    step_executed=False,
                    reasoning="",
                    yielded_control=True,
                    retryable_failure=bool(exc.retryable),
                )
            if response_content and _typed_world_model_enabled():
                self._update_summarized_knowledge_from_assistant(response_content)

            # Get tool calls — use structured vLLM calls if available, else regex parse
            # IMPORTANT: Check tool calls BEFORE checking empty content!
            # When --enable-auto-tool-choice is used, models often return tool calls
            # with empty content (no text, just the function call).
            if vllm_tool_calls:
                # vLLM mode: structured tool calls from API
                tool_calls = []
                for tc_dict in vllm_tool_calls:
                    tool_calls.append(ToolCall(
                        name=tc_dict.get("name", ""),
                        parameters=tc_dict.get("arguments", {}),
                        raw=str(tc_dict),
                        call_id=str(tc_dict.get("id", "")),
                        call_type=str(tc_dict.get("type", "function")),
                    ))
            else:
                # Transformers mode (or vLLM returned no structured calls): regex parse
                # Also try to recover tool call markup from content (Tufa approach)
                tool_calls = parse_tool_calls(response_content)

            if not tool_calls:
                recovered = recover_tool_calls_from_markup(response_reasoning)
                if recovered:
                    logger.info(
                        "Agent: Recovered %d tool call(s) from reasoning markup (turn=%d)",
                        len(recovered), turn + 1,
                    )
                    tool_calls = recovered
                    response_reasoning = _strip_recovered_tool_markup(response_reasoning)

            if tool_calls and response_content:
                response_content = _strip_recovered_tool_markup(response_content)

            # Add assistant message to conversation (for context continuity)
            # In vLLM mode with tool calls, content may be empty — that's normal
            if tool_calls and native_tool_history:
                native_calls = []
                for index, tc in enumerate(tool_calls):
                    if not tc.call_id:
                        tc.call_id = f"python-{turn + 1}-{index + 1}"
                    native_calls.append({
                        "id": tc.call_id,
                        "type": tc.call_type or "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.parameters, ensure_ascii=True),
                        },
                    })
                assistant_message = {
                    "role": "assistant",
                    "content": response_content or None,
                    "tool_calls": native_calls,
                }
                if preserve_reasoning and response_reasoning:
                    assistant_message["reasoning"] = response_reasoning
                messages.append(assistant_message)
            elif response_content and response_content.strip():
                assistant_message = {
                    "role": "assistant",
                    "content": response_content,
                }
                if preserve_reasoning and response_reasoning:
                    assistant_message["reasoning"] = response_reasoning
                messages.append(assistant_message)
            elif vllm_tool_calls or tool_calls:
                # Model returned tool calls without text content — reconstruct assistant message
                tool_summaries = [f"Called {tc.name}({list(tc.parameters.keys())})" for tc in tool_calls]
                messages.append({"role": "assistant", "content": "[Tool call: " + "; ".join(tool_summaries) + "]"})
            else:
                # No content and no tool calls — but was the model thinking?
                if response_reasoning and response_reasoning.strip():
                    # ROOT CAUSE FIX: The model was THINKING but didn't produce content/tool_call.
                    # This is NOT an "empty response" — the model's thinking just didn't conclude.
                    # Include the reasoning in the conversation so it can continue, and prompt for action.
                    logger.info(
                        "Agent: LLM thinking-only response (turn=%d, reasoning=%d chars) — sending followup",
                        turn + 1, len(response_reasoning),
                    )
                    assistant_message = {"role": "assistant", "content": None}
                    if preserve_reasoning:
                        assistant_message["reasoning"] = response_reasoning
                    else:
                        assistant_message["content"] = (
                            "[Prior analysis omitted from persistent history]"
                        )
                    messages.append(assistant_message)
                else:
                    # TRULY empty — no content, no tool_calls, no reasoning
                    logger.warning(
                        "Agent: LLM returned completely empty response (turn=%d) — sending followup prompt",
                        turn + 1,
                    )
                    messages.append({"role": "assistant", "content": "(thinking)"})
                messages.append({"role": "user", "content": followup_prompt})
                continue

            if not tool_calls:
                # No tool call — model generated text without calling a tool
                # ROOT CAUSE FIX: Try to recover tool calls from reasoning/content markup
                # (Tufa's key mechanism: model sometimes puts tool call markup in reasoning
                #  instead of emitting it as a structured tool call)
                logger.info(
                    "Agent: No tool calls, prompting for action (content_preview=%r, reasoning_len=%d)",
                    response_content[:200], len(response_reasoning),
                )
                has_markup = "<function=" in response_content or "<tool_call" in response_content.lower()
                has_reasoning_markup = "<function=" in response_reasoning

                # Try to recover tool calls from reasoning (Tufa approach)
                if has_reasoning_markup and not tool_calls:
                    recovered = recover_tool_calls_from_markup(response_reasoning)
                    if recovered:
                        logger.info(
                            "Agent: Recovered %d tool call(s) from reasoning markup (turn=%d)",
                            len(recovered), turn + 1,
                        )
                        tool_calls = recovered
                        has_markup = False  # Already recovered, skip markup warning
                if has_markup:
                    # Model tried to call tool but vLLM didn't parse it as structured call
                    logger.warning(
                        "Agent: Tool call markup detected in text but not parsed as structured call (turn=%d)",
                        turn + 1,
                    )

                # If we still have no tool calls after recovery, prompt for action
                if not tool_calls:
                    logger.info("Agent: No tool calls, prompting for action")
                    messages.append({"role": "user", "content": followup_prompt})
                    continue
                # If we recovered tool calls, fall through to process them

            # Process tool calls
            for tool_index, tc in enumerate(tool_calls):
                if tc.name == "python":
                    # Arguments may be a dict (vLLM) or a string-valued dict (regex parse)
                    code = tc.parameters.get("code", "")
                    if not code:
                        append_tool_result(
                            tc,
                            "The code parameter was empty. Provide non-empty Python code.",
                        )
                        continue

                    # Clean code: remove markdown code fences and leading prose
                    # (Root cause fix: model sometimes wraps code in ```python...```
                    #  or adds explanatory text before the code)
                    code = _clean_python_code(code)
                    if (
                        _typed_world_model_enabled()
                        and _env_flag("ARC_CODE_COMMENT_MEMORY", True)
                    ):
                        self._update_summarized_knowledge(
                            _extract_scientist_note_from_code(code)
                        )
                    code_hash_full = hashlib.sha1(
                        code.encode("utf-8", errors="replace")
                    ).hexdigest()
                    evidence_key = (analysis_state_fingerprint, code_hash_full)
                    actionful_key = (visible_signature, code_hash_full)
                    replan_message = self._maybe_request_actionful_replan(actionful_key)
                    if replan_message is not None:
                        append_tool_result(tc, replan_message)
                        self.llm._debug_log(
                            f"actionful replan: game={self.game_id}, turn={turn + 1}, "
                            f"state_hash={visible_signature[:12]}, code_hash={code_hash_full[:12]}"
                        )
                        continue
                    if (
                        _env_flag("ARC_PERSISTENT_CODE_EVIDENCE", True)
                        and evidence_key in self._failed_code_evidence
                    ):
                        prior_result = self._failed_code_evidence[evidence_key]
                        self._failed_code_evidence.move_to_end(evidence_key)
                        skipped_message = (
                            "This exact Python code already ran in the identical state "
                            "without a confirmed environment action, so the sandbox was "
                            "not run again. Revise the code using the prior result below.\n"
                            + prior_result
                        )
                        append_tool_result(tc, skipped_message)
                        self.llm._debug_log(
                            f"python evidence skip: game={self.game_id}, turn={turn + 1}, "
                            f"state_hash={analysis_state_fingerprint[:12]}, "
                            f"code_hash={code_hash_full[:12]}"
                        )
                        no_progress_signature = (
                            "evidence_skip",
                            analysis_state_fingerprint,
                            code_hash_full,
                        )
                        if no_progress_signature == previous_no_progress_signature:
                            repeated_no_progress += 1
                        else:
                            repeated_no_progress = 2
                            previous_no_progress_signature = no_progress_signature
                        if repeated_no_progress >= 3:
                            logger.warning(
                                "Agent: repeated identical failed-code evidence; "
                                "returning retryable failure"
                            )
                            stop_after_no_progress = True
                            break
                        continue
                    try:
                        compile(code, "<python_tool>", "exec")
                    except SyntaxError as exc:
                        code_hash = code_hash_full[:12]
                        syntax_message = (
                            f"Python syntax error: {exc.msg} "
                            f"(line {exc.lineno}, offset {exc.offset}). "
                            "Return corrected Python code."
                        )
                        self.llm._debug_log(
                            f"python syntax error: game={self.game_id}, turn={turn + 1}, "
                            f"code_hash={code_hash}, line={exc.lineno}, offset={exc.offset}"
                        )
                        self._remember_failed_code(evidence_key, syntax_message)
                        append_tool_result(tc, syntax_message)
                        continue
                    self.llm._debug_log(
                        f"python tool: game={self.game_id}, turn={turn + 1}, "
                        f"code_len={len(code)}, code_has_action={'action(' in code}"
                    )

                    if should_stop is not None and should_stop():
                        logger.info("Agent: stop requested before Python tool execution")
                        append_tool_result(tc, "Not executed because the session deadline was reached.")
                        break

                    # Run code in sandbox
                    self._total_sandbox_calls += 1
                    result = self._run_python_tool(code)

                    # Build result message
                    result_msg = self._format_sandbox_result(result)

                    # ROOT CAUSE FIX: If code ran but no action was called,
                    # append a strong reminder that action() is mandatory.
                    # Without this, the model can waste all 12 turns on inspection-only code.
                    if result.success and not result.action_results and not result.error:
                        if allow_inspection:
                            no_action_reminder = (
                                "\n\nNo environment action was executed. Use this new evidence to "
                                "choose a defensible probe or plan. Do not repeat the same inspection."
                            )
                        else:
                            no_action_reminder = (
                                "\n\nIMPORTANT: Your code ran but did NOT call action(). "
                                "You MUST call action() before this Python tool call returns."
                            )
                        result_msg += no_action_reminder

                    append_tool_result(tc, result_msg)

                    logger.info(
                        "Agent: Sandbox result: success=%s, actions=%d, error=%s, elapsed=%.2fs",
                        result.success, len(result.action_results),
                        result.error or "None", result.elapsed,
                    )
                    executed_count = sum(
                        max(
                            0,
                            int(item.get("executed_count", 1 if item.get("executed") else 0) or 0),
                        )
                        for item in result.action_results
                        if isinstance(item, dict)
                    )
                    if executed_count <= 0 or result.error:
                        self._remember_failed_code(evidence_key, result_msg)
                    else:
                        self._observe_actionful_program(actionful_key, result)
                    self.llm._debug_log(
                        f"sandbox result: game={self.game_id}, turn={turn + 1}, "
                        f"success={result.success}, actions={len(result.action_results)}, "
                        f"executed={executed_count}, error={bool(result.error)}, "
                        f"error_type={(result.error or '').split(':', 1)[0] or 'none'}, "
                        f"code_hash={hashlib.sha1(code.encode('utf-8', errors='replace')).hexdigest()[:12]}, "
                        f"elapsed={result.elapsed:.2f}s"
                    )

                    # If any action was executed, mark step_executed
                    if executed_count > 0:
                        step_executed = True
                        repeated_no_progress = 0
                        if _env_flag("ARC_TUFA_STEP_SUMMARY", True):
                            self._last_step_summary = self._summarize_step_sequence(
                                result.action_results
                            )
                            self._update_summarized_knowledge_from_step_summary()
                        reasoning = result.output[:500] if result.output else ""
                        if native_tool_history:
                            for skipped in tool_calls[tool_index + 1:]:
                                if skipped.call_id:
                                    messages.append({
                                        "role": "tool",
                                        "tool_call_id": skipped.call_id,
                                        "content": (
                                            "Not executed because an earlier tool call already "
                                            "performed an environment action; re-ground on the new state."
                                        ),
                                    })
                        break  # Stop after successful action execution
                    else:
                        no_progress_signature = (
                            bool(result.success),
                            (result.output or "").strip()[:2000],
                            (result.error or "").strip()[:500],
                        )
                        if no_progress_signature == previous_no_progress_signature:
                            repeated_no_progress += 1
                        else:
                            repeated_no_progress = 1
                            previous_no_progress_signature = no_progress_signature

                    # Stop repeated inspection-only turns and return a retryable failure.
                    if repeated_no_progress >= 3:
                        logger.warning(
                            "Agent: %d consecutive turns with no action — returning retryable failure",
                            repeated_no_progress,
                        )
                        stop_after_no_progress = True
                        break

                    if result.error:
                        # Let LLM retry
                        pass
                else:
                    append_tool_result(tc, f"Unknown tool: {tc.name}. Only 'python' is available.")

            if step_executed or stop_after_no_progress:
                break

        # Persist history (last few exchanges)
        if _env_flag("ARC_TUFA_HISTORY_TRIM", True):
            self._history_messages = _persistent_history_messages(
                messages,
                max_assistant_turns=30,
            )
        else:
            self._history_messages = _recent_complete_history(messages, 20)

        if not step_executed:
            logger.warning("Agent: No actions executed; returning a retryable failure")

        return AnalyzerTurnResult(
            step_executed=step_executed,
            reasoning=reasoning,
            yielded_control=True,
            retryable_failure=not step_executed,
        )

    def _run_python_tool(self, code: str) -> SandboxResult:
        """Execute Python tool via sandbox subprocess with action callback.

        The key innovation: when sandbox calls action(), it sends JSON to host,
        host calls env.step(), returns result, sandbox refreshes state.
        """
        # Track terminal state within this sandbox execution
        terminal_action_result = [None]  # Use list for closure mutability
        tool_checkpoint_result = [None]
        tool_confirmed_actions = [0]
        host_action_trace = []

        def _handle_action(actions: list) -> dict:
            """Closure: called when sandbox's action() sends actions to host.

            1. Normalize actions (model names → engine names)
            2. Check if already terminal
            3. Call env.step() via _step_env_callback
            4. Update _current_valid_actions
            5. Check terminal conditions
            6. Return refreshed state to sandbox
            """
            # Normalize actions for env
            normalized = self._normalize_python_actions(actions)

            if (
                tool_checkpoint_result[0] is not None
                and terminal_action_result[0] is None
            ):
                requested_actions = [canonical_action_signature(item) for item in normalized]
                compact_payload = {
                    "executed": False,
                    "error": None,
                    "action_num": self.actions_taken,
                    "level": self.current_level,
                    "valid_actions": to_model_actions(self._current_valid_actions),
                    "board_changed": False,
                    "done": False,
                    "level_completed": False,
                    "game_over": False,
                    "run_complete": False,
                    "requested_count": len(normalized),
                    "executed_count": 0,
                    "deferred_count": len(normalized),
                    "requested_actions": requested_actions,
                    "executed_actions": [],
                    "deferred_actions": requested_actions,
                    "stopped_early": True,
                    "checkpoint_reached": True,
                    "stop_reason": "tool_action_checkpoint",
                    "stop_detail": "The Python tool action budget is exhausted; return to the model.",
                }
                self._last_action_result = dict(compact_payload)
                return {
                    "type": "action_result",
                    "action_result": compact_payload,
                    "state": self._serialized_runtime_state(),
                }

            # Check if already terminal
            if terminal_action_result[0] is not None:
                terminal_payload = terminal_action_result[0]
                if not _env_flag("ARC_TERMINAL_CALLBACK_GUARD", True):
                    return {
                        "type": "action_result",
                        "action_result": terminal_payload,
                        "state": self._serialized_runtime_state(),
                    }
                reason = _terminal_action_reason(terminal_payload) or "terminal_state"
                requested_actions = []
                for item in normalized:
                    if isinstance(item, dict):
                        requested_actions.append(
                            _format_action_display(
                                str(item.get("action", "")),
                                {key: value for key, value in item.items() if key != "action"},
                            )
                        )
                    else:
                        requested_actions.append(str(item))
                compact_payload = {
                    "executed": False,
                    "error": "No action was executed because the previous action reached a terminal transition.",
                    "action_num": terminal_payload.get("action_num"),
                    "level": terminal_payload.get("level"),
                    "score": terminal_payload.get("score"),
                    "reward": 0.0,
                    "state": terminal_payload.get("state"),
                    "valid_actions": [],
                    "board_changed": False,
                    "done": bool(terminal_payload.get("done")),
                    "level_completed": bool(terminal_payload.get("level_completed")),
                    "game_over": bool(terminal_payload.get("game_over")),
                    "run_complete": bool(terminal_payload.get("run_complete")),
                    "requested_count": len(normalized),
                    "executed_count": 0,
                    "requested_actions": requested_actions,
                    "executed_actions": [],
                    "stopped_early": True,
                    "stop_reason": f"previous_{reason}",
                    "stop_detail": _terminal_action_stop_detail(reason),
                }
                self._last_action_result = dict(compact_payload)
                return {
                    "type": "action_result",
                    "action_result": compact_payload,
                    "state": self._serialized_runtime_state(next_valid=[]),
                }

            # Execute env.step() — the critical call
            tool_limit = _env_int("ARC_TOOL_ACTION_LIMIT", 32, maximum=512)
            remaining_tool_actions = max(0, tool_limit - tool_confirmed_actions[0])
            submitted_actions = normalized[:remaining_tool_actions]
            tool_deferred = normalized[remaining_tool_actions:]
            if not submitted_actions:
                tool_checkpoint_result[0] = {"stop_reason": "tool_action_checkpoint"}
                return _handle_action(normalized)

            raw_payload = (
                self._step_env_callback({"actions": submitted_actions})
                if self._step_env_callback
                else {"executed": False, "error": "No environment action callback configured"}
            )
            confirmed_now = max(
                0,
                int(raw_payload.get(
                    "executed_count",
                    1 if raw_payload.get("executed") else 0,
                ) or 0),
            )
            tool_confirmed_actions[0] += confirmed_now
            if tool_deferred:
                requested_actions = [canonical_action_signature(item) for item in normalized]
                executed_actions = list(raw_payload.get("executed_actions") or [])
                host_deferred = list(raw_payload.get("deferred_actions") or [])
                outer_deferred = [
                    canonical_action_signature(item) for item in tool_deferred
                ]
                combined_deferred = host_deferred + outer_deferred
                existing_stop_reason = raw_payload.get("stop_reason")
                raw_payload.update({
                    "requested_count": len(normalized),
                    "requested_actions": requested_actions,
                    "executed_count": confirmed_now,
                    "executed_actions": executed_actions,
                    "deferred_count": len(combined_deferred),
                    "deferred_actions": combined_deferred,
                    "stopped_early": True,
                    "checkpoint_reached": True,
                    "stop_reason": existing_stop_reason or "tool_action_checkpoint",
                })
            if confirmed_now > 0:
                host_action_trace.extend(list(raw_payload.get("transition_trace") or []))
            compact_payload = self._compact_action_result(raw_payload)
            stop_reason = str(compact_payload.get("stop_reason") or "")
            if stop_reason:
                self._stop_reason_counts[stop_reason] += 1
            if _env_flag("ARC_EXACT_RUNTIME_HISTORY", True):
                self._sync_runtime_history(raw_payload.get("history") or [])

            # Update valid actions
            next_valid = raw_payload.get("valid_actions")
            if isinstance(next_valid, list):
                self._current_valid_actions = normalize_valid_actions(next_valid)

            # Check terminal
            if _terminal_action_reason(compact_payload):
                terminal_action_result[0] = compact_payload
                self._pending_terminal_result = dict(compact_payload)
            if (
                tool_confirmed_actions[0] >= tool_limit
                or compact_payload.get("checkpoint_reached")
                or compact_payload.get("prediction_mismatch")
                or compact_payload.get("valid_actions_changed")
            ):
                tool_checkpoint_result[0] = compact_payload

            self._last_action_result = dict(compact_payload)

            # Update frame history if new grid available
            new_grid = raw_payload.get("grid")
            if new_grid:
                self.frame_history.append(new_grid)
                if len(self.frame_history) > 30:
                    self.frame_history.pop(0)

            # Return refreshed state to sandbox
            return {
                "type": "action_result",
                "action_result": compact_payload,
                "state": self._serialized_runtime_state(next_valid=next_valid),
            }

        # Build initial state for sandbox
        initial_state = self._serialized_runtime_state()

        # Run sandbox
        result = run_sandboxed_python(
            code=code,
            timeout_seconds=self.sandbox_timeout,
            initial_state=initial_state,
            action_handler=_handle_action,
        )

        self._total_actions += sum(
            max(
                0,
                int(item.get("executed_count", 1 if item.get("executed") else 0) or 0),
            )
            for item in result.action_results
            if isinstance(item, dict)
        )
        result.host_action_trace = host_action_trace

        return result

    def _sync_runtime_history(self, history: list) -> None:
        """Synchronize exact action/frame snapshots supplied by GameSession."""
        normalized = []
        for entry in history[-30:]:
            if not isinstance(entry, dict):
                continue
            grid = entry.get("grid") or []
            normalized.append({
                "action": str(entry.get("action", "")),
                "grid": grid,
                "level": int(entry.get("level", self.current_level) or 1),
                "step": int(entry.get("step", 0) or 0),
                "valid_actions": normalize_valid_actions(entry.get("valid_actions") or []),
                "result": dict(entry.get("result") or {}),
            })
        if normalized:
            self._runtime_history = normalized
            self.frame_history = [entry["grid"] for entry in normalized if entry["grid"]]

    def _normalize_python_actions(self, actions: list) -> list:
        """Convert sandbox action format to engine format for env.step().

        Sandbox sends actions like:
            [{"action": "LEFT"}, {"action": "MOUSE", "row": 5, "col": 10}]
        Convert to engine format:
            [{"action": "ACTION3"}, {"action": "ACTION6", "row": 5, "col": 10}]
        """
        result = []
        for a in actions:
            if isinstance(a, str):
                result.append(to_engine_action(a))
            elif isinstance(a, dict):
                action_dict = dict(a)
                action_name = action_dict.get("action", "")
                # Convert model name to engine name
                engine_name = to_engine_action(action_name)
                action_dict["action"] = engine_name
                result.append(action_dict)
            else:
                result.append(str(a))
        return result

    def _serialized_runtime_state(self, next_valid: list = None) -> dict:
        """Build the state dict to send to sandbox.

        Includes: current_frame, history, valid_actions, last_action_result.
        """
        current_grid = self.frame_history[-1] if self.frame_history else []
        prev_grid = self.frame_history[-2] if len(self.frame_history) >= 2 else []

        valid = next_valid if next_valid is not None else self._current_valid_actions
        model_valid = to_model_actions(normalize_valid_actions(valid))

        # Build current frame payload
        current_frame_payload = {
            "grid": current_grid,
            "ascii": format_grid_ascii(current_grid),
            "step": self.actions_taken,
            "level": self.current_level,
            "shape": [len(current_grid), len(current_grid[0]) if current_grid else 0],
            "valid_actions": model_valid,
        }

        # Build history payload (simplified — last 10 entries)
        history_payload = []
        if _env_flag("ARC_EXACT_RUNTIME_HISTORY", True) and self._runtime_history:
            source_history = self._runtime_history[-10:]
        else:
            source_history = [
                {"action": f"step_{i}", "grid": grid, "step": i, "level": self.current_level}
                for i, grid in enumerate(self.frame_history[-10:])
            ]
        for entry in source_history:
            grid = entry.get("grid") or []
            history_payload.append({
                "action": entry.get("action", ""),
                "valid_actions": to_model_actions(entry.get("valid_actions") or []),
                "result": dict(entry.get("result") or {}),
                "frame": {
                    "grid": grid,
                    "ascii": format_grid_ascii(grid),
                    "step": entry.get("step", 0),
                    "level": entry.get("level", self.current_level),
                    "shape": [len(grid), len(grid[0]) if grid else 0],
                    "valid_actions": to_model_actions(entry.get("valid_actions") or []),
                },
            })

        last_action = None
        for entry in reversed(self._runtime_history):
            action = str(entry.get("action", "") or "").strip()
            if not action or action.lower() == "init":
                continue
            result = entry.get("result") or {}
            if isinstance(result, dict) and result.get("executed") is False:
                continue
            last_action = to_model_action(action) if re.fullmatch(r"ACTION\d+", action) else action
            break
        if last_action is None:
            last_action = (self._last_action_result or {}).get("action_display")

        return {
            "current_frame": current_frame_payload,
            "history": history_payload,
            "valid_actions": model_valid,
            "last_action_result": self._last_action_result or {},
            "last_action": last_action,
        }

    @staticmethod
    def _compact_action_result(payload: dict) -> dict:
        """Compact action result — remove large grid data for sandbox."""
        return {
            "executed": bool(payload.get("executed", False)),
            "error": payload.get("error"),
            "action_num": payload.get("action_num"),
            "level": payload.get("level"),
            "score": payload.get("score"),
            **({
                "reward": payload.get("reward"),
                "state": payload.get("state"),
                "action_name": payload.get("action_name"),
                "action_data": payload.get("action_data", {}),
                "stop_detail": payload.get("stop_detail"),
                "run_elapsed_seconds": payload.get("run_elapsed_seconds"),
                "time_remaining_seconds": payload.get("time_remaining_seconds"),
            } if _env_flag("ARC_ACTION_RESULT_METADATA", True) else {}),
            "valid_actions": payload.get("valid_actions", []),
            "board_changed": bool(payload.get("board_changed", False)),
            "done": bool(payload.get("done", False)),
            "level_completed": bool(payload.get("level_completed", False)),
            "game_over": bool(payload.get("game_over", False)),
            "run_complete": bool(payload.get("run_complete", False)),
            "action_display": payload.get("action_display"),
            "requested_count": int(payload.get("requested_count", 0) or 0),
            "executed_count": int(
                payload.get("executed_count", 1 if payload.get("executed") else 0) or 0
            ),
            "requested_actions": payload.get("requested_actions", []),
            "executed_actions": payload.get("executed_actions", []),
            "deferred_count": int(payload.get("deferred_count", 0) or 0),
            "deferred_actions": payload.get("deferred_actions", []),
            "stopped_early": bool(payload.get("stopped_early", False)),
            "checkpoint_reached": bool(payload.get("checkpoint_reached", False)),
            "prediction_mismatch": bool(payload.get("prediction_mismatch", False)),
            "valid_actions_changed": bool(payload.get("valid_actions_changed", False)),
            "stop_reason": payload.get("stop_reason"),
        }

    def _format_sandbox_result(self, result: SandboxResult) -> str:
        """Format sandbox result as a message for the LLM."""
        parts = ["=== Python Execution Result ==="]
        parts.append(f"Success: {result.success}")
        if result.output:
            parts.append(f"Output:\n{result.output[:3000]}")
        if result.action_results:
            confirmed_actions = sum(
                max(
                    0,
                    int(item.get("executed_count", 1 if item.get("executed") else 0) or 0),
                )
                for item in result.action_results
                if isinstance(item, dict)
            )
            parts.append(f"Action calls: {len(result.action_results)}")
            parts.append(f"Confirmed environment actions: {confirmed_actions}")
            for i, ar in enumerate(result.action_results[:5]):
                parts.append(f"  {i+1}. {ar}")
        if result.error:
            parts.append(f"Error: {result.error[:500]}")
        parts.append(f"Execution time: {result.elapsed:.2f}s")
        return "\n".join(parts)

    def _build_user_message(self, current_grid: list) -> dict:
        """Build the user message with current game state, optionally including grid image.

        Returns an OpenAI-format message dict. If MULTIMODAL_CONTEXT=current_grid,
        the message includes both text and an image_url part.
        """
        model_valid = to_model_actions(self._current_valid_actions)

        # Frame diff
        frame_diff = "(no previous frame)"
        if len(self.frame_history) >= 2:
            frame_diff = self._compute_frame_diff(self.frame_history[-2], self.frame_history[-1])

        parts = [
            "=== CURRENT STATE ===",
            f"Completed levels: {self.levels_completed}",
            f"Current level: {self.current_level}",
            f"Environment actions used: {self.actions_taken}",
            f"Valid actions: {', '.join(model_valid)}",
            "",
            "=== RECENT FRAME DIFF ===",
            frame_diff,
        ]
        if self._last_step_summary:
            executed_actions = self._last_step_summary.get("executed_actions") or []
            parts.extend([
                "",
                "=== LAST STEP SUMMARY ===",
                self._describe_last_outcome(self._last_step_summary),
                "Executed actions: " + (
                    ", ".join(str(name) for name in executed_actions[:10])
                    if executed_actions else "none"
                ),
            ])
        if _typed_world_model_enabled():
            knowledge_lines = self._summarized_knowledge_lines()
            if knowledge_lines:
                parts.extend(["", *knowledge_lines])
            parts.extend([
                "",
                "Before executing new actions, revise the compact scientist note in the leading Python comments.",
                "Use only relevant labeled comments such as:",
                "# Confirmed rules: each entry starts [ACTION | field=true] and only restates that observation",
                "# Hypotheses: uncertain state variables or action effects",
                "# Disconfirmed: hypotheses falsified by observations",
                "# Current goal: current evidence-based objective",
                "# Plan: next probe or reliable sequence",
                "# Cross-level notes: mechanics confirmed across level boundaries",
                "Missing labels keep prior values; use clear to delete a stale field. Do not put full boards in the note.",
            ])

        if _env_flag("ARC_EXECUTABLE_WORLD_MODEL", True):
            current_signature = visible_state_signature(
                current_grid,
                self.current_level,
                self._current_valid_actions,
            )
            ewm_lines = self._executable_world_model.context_lines(
                current_signature,
                include_sequences=_env_flag("ARC_SEMANTIC_OUTCOME_MEMORY", True),
            )
            if ewm_lines:
                parts.extend(["", "=== EXECUTABLE WORLD MODEL EVIDENCE ===", *ewm_lines])

        parts.extend([
            "",
            "Use current_frame.segmentation as the primary view and inspect only what is needed.",
            "Call action(actions) from inside Python once the evidence supports a defensible probe or plan.",
            "Stop immediately after level_completed, game_over, run_complete, or done.",
        ])

        text_prompt = "\n".join(parts)

        # Check if multimodal image should be included
        multimodal = os.environ.get("MULTIMODAL_CONTEXT", "").strip().lower()
        if multimodal == "current_grid" and current_grid:
            try:
                image_upscale = max(1, int(os.environ.get("MULTIMODAL_UPSCALE", "4")))
            except ValueError:
                image_upscale = 4
            image_data_url = grid_to_png_data_url(current_grid, upscale=image_upscale)
            if image_data_url:
                return {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{text_prompt}\n\nCurrent grid image:"},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_data_url},
                        },
                    ],
                }

        return {"role": "user", "content": text_prompt}

    def _compute_frame_diff(self, prev: list, curr: list) -> str:
        """Compute a human-readable diff between two frames."""
        if not prev or not curr:
            return "(frame unavailable)"
        changes = 0
        transitions = defaultdict(int)
        h = min(len(prev), len(curr))
        w = min(len(prev[0]), len(curr[0])) if h > 0 else 0
        for r in range(h):
            for c in range(w):
                if c < len(prev[r]) and c < len(curr[r]):
                    old_val = int(prev[r][c])
                    new_val = int(curr[r][c])
                    if old_val != new_val:
                        changes += 1
                        transitions[(old_val, new_val)] += 1
        if changes == 0:
            return "No changes between frames."
        lines = [f"Changed cells: {changes}"]
        for (old_c, new_c), cnt in sorted(transitions.items(), key=lambda x: -x[1])[:5]:
            old_ch = ARC_COLOR_CHARS[old_c] if old_c < len(ARC_COLOR_CHARS) else "?"
            new_ch = ARC_COLOR_CHARS[new_c] if new_c < len(ARC_COLOR_CHARS) else "?"
            lines.append(f"  {old_c}({old_ch})->{new_c}({new_ch}): {cnt} cells")
        return "\n".join(lines)

    def get_stats(self) -> dict:
        """Return agent statistics."""
        return {
            "total_games": self._total_games,
            "games_completed": self._games_completed,
            "total_llm_calls": self._total_llm_calls,
            "total_sandbox_calls": self._total_sandbox_calls,
            "total_actions": self._total_actions,
            "llm_stub_mode": self.llm.stub_mode,
            "llm_latency_samples": self.llm.get_latency_samples(),
            "executable_world_model": _counter_snapshot(
                self._executable_world_model.stats(), EWM_TELEMETRY_KEYS
            ),
            "behavior_telemetry": _counter_snapshot(
                self._behavior_telemetry, BEHAVIOR_TELEMETRY_KEYS
            ),
            "continuation": _counter_snapshot(
                self._continuation_telemetry, CONTINUATION_TELEMETRY_KEYS
            ),
            "memory": _counter_snapshot(
                self._memory_telemetry, MEMORY_TELEMETRY_KEYS
            ),
            "stop_reason_counts": {
                str(key): int(value)
                for key, value in sorted(self._stop_reason_counts.items())
            },
        }


def _terminal_action_reason(result: dict) -> Optional[str]:
    """Return the terminal transition represented by an action result."""
    if not result:
        return None
    if result.get("run_complete"):
        return "run_complete"
    if result.get("game_over"):
        return "game_over"
    if result.get("level_completed"):
        return "level_completed"
    if result.get("done"):
        return "done"
    return None


def _terminal_action_stop_detail(reason: Optional[str]) -> str:
    if reason == "run_complete":
        return "No further actions were executed because the run is already complete."
    if reason == "game_over":
        return (
            "No further actions were executed because the previous action reached GAME_OVER; "
            "the runner will auto-reset before the next analyzer turn."
        )
    if reason == "level_completed":
        return (
            "No further actions were executed because the previous action completed a level; "
            "re-ground on the new scene before acting again."
        )
    if reason == "done":
        return "No further actions were executed because the environment reported done."
    return "No further actions were executed because the previous action reached a terminal state."


# ===========================================================================
# 10. GAME RUNNER (based on Tufa's solver.py)
# ===========================================================================

@dataclass
class Frame:
    """A snapshot of the game board."""
    grid: list
    step: int = 0
    level: int = 1

    @property
    def shape(self):
        return (len(self.grid), len(self.grid[0]) if self.grid else 0)


@dataclass
class GameSession:
    """Manage a single game session — play loop, auto-RESET, state tracking."""
    agent: CodeGenAgent
    env: Any  # arc_agi Arcade environment
    game_id: str
    started_at: float = 0.0
    history_entries: list = field(default_factory=list)
    action_count: int = 0
    max_actions: int = 15000
    game_timeout: int = GAME_TIMEOUT
    hard_deadline: Optional[float] = None
    _last_frame_raw: Any = None
    _last_grid: list = field(default_factory=list)
    _level_number: int = 1

    def current_frame(self) -> Frame:
        """Build a Frame from the current state."""
        return Frame(
            grid=self._last_grid,
            step=self.action_count,
            level=self._level_number,
        )

    def _grid_from_state(self) -> list:
        """Extract grid from current observation_space."""
        try:
            frame_raw = self._last_frame_raw
            if frame_raw is None:
                return []
            if hasattr(frame_raw, 'frame') and frame_raw.frame:
                grid = frame_raw.frame[-1]
            else:
                return []
            if hasattr(grid, "tolist"):
                return grid.tolist()
            elif grid and not isinstance(grid[0], list):
                return [list(row) for row in grid]
            return grid
        except Exception:
            return []

    def _level_from_state(self) -> int:
        """Get current level number."""
        try:
            lc = int(getattr(self._last_frame_raw, "levels_completed", 0) or 0)
            return lc + 1
        except Exception:
            return 1

    def seed_initial_history(self) -> None:
        """Seed the initial history entry from the starting state."""
        self._last_grid = self._grid_from_state()
        self._level_number = self._level_from_state()
        try:
            valid_actions = normalize_valid_actions(
                getattr(self._last_frame_raw, "available_actions", []) or []
            )
        except Exception as exc:
            logger.warning("Cannot seed valid actions; failing closed: %s", exc)
            valid_actions = []
        self.history_entries.append({
            "action": "init",
            "grid": self._last_grid,
            "level": self._level_number,
            "step": self.action_count,
            "valid_actions": list(valid_actions),
            "result": {},
        })
        if hasattr(self.agent, "actions_taken"):
            self.agent.actions_taken = self.action_count
        if hasattr(self.agent, "levels_completed"):
            self.agent.levels_completed = int(
                getattr(self._last_frame_raw, "levels_completed", 0) or 0
            )
        if hasattr(self.agent, "current_level"):
            self.agent.current_level = self._level_number
        if hasattr(self.agent, "_current_valid_actions"):
            self.agent._current_valid_actions = list(valid_actions)
        if hasattr(self.agent, "_sync_runtime_history"):
            self.agent._sync_runtime_history(self.history_entries)

    def timing_payload(self) -> dict:
        if self.started_at > 0:
            elapsed = max(0.0, time.time() - self.started_at)
        else:
            elapsed = 0.0
        remaining = max(0.0, float(self.game_timeout) - elapsed)
        if self.hard_deadline is not None:
            remaining = min(remaining, max(0.0, self.hard_deadline - time.monotonic()))
        return {
            "run_elapsed_seconds": elapsed,
            "time_remaining_seconds": remaining,
        }

    def step_env(self, arguments: dict) -> dict:
        """Execute a checkpointed action batch and verify every observed edge."""
        actions_list = arguments.get("actions", [])
        if not isinstance(actions_list, list) or not actions_list:
            return {"executed": False, "error": "actions must be a non-empty list"}

        executed_payloads = []
        requested_actions = [canonical_action_signature(action) for action in actions_list]
        checkpoint_enabled = _env_flag("ARC_CHECKPOINT_EXECUTION", True)
        call_limit = _env_int("ARC_ACTION_CALL_LIMIT", 16, maximum=256)
        executable_actions = actions_list[:call_limit] if checkpoint_enabled else actions_list
        try:
            start_valid = normalize_valid_actions(
                getattr(self._last_frame_raw, "available_actions", []) or []
            )
        except Exception:
            start_valid = []
        start_state = visible_state_signature(
            self._last_grid,
            self._level_number,
            start_valid,
        )
        ewm = getattr(self.agent, "_executable_world_model", None)
        ewm_enabled = (
            _env_flag("ARC_EXECUTABLE_WORLD_MODEL", True)
            and isinstance(ewm, ExecutableWorldModel)
        )
        semantic_outcome_enabled = (
            ewm_enabled and _env_flag("ARC_SEMANTIC_OUTCOME_MEMORY", True)
        )
        executable_signatures = [
            canonical_action_signature(action) for action in executable_actions
        ]
        stop_reason = None
        prediction_mismatch = False
        valid_actions_changed = False
        for action_index, action_dict in enumerate(executable_actions):
            pre_grid = self._last_grid
            pre_level = self._level_number
            try:
                pre_valid = normalize_valid_actions(
                    getattr(self._last_frame_raw, "available_actions", []) or []
                )
            except Exception:
                pre_valid = []
            pre_state = visible_state_signature(pre_grid, pre_level, pre_valid)
            if semantic_outcome_enabled and _env_flag("ARC_EWM_HARD_BLOCK", False):
                remaining_signatures = executable_signatures[action_index:]
                blocked_prefix = next(
                    (
                        remaining_signatures[:prefix_length]
                        for prefix_length in range(1, len(remaining_signatures) + 1)
                        if ewm.should_block_sequence(
                            pre_state,
                            remaining_signatures[:prefix_length],
                        )
                    ),
                    None,
                )
                if blocked_prefix is not None:
                    stop_reason = "repeated_terminal_sequence"
                    if not executed_payloads:
                        return {
                            "executed": False,
                            "error": (
                                "Exact action-sequence prefix blocked after two identical "
                                "GAME_OVER outcomes"
                            ),
                            "requested_count": len(actions_list),
                            "executed_count": 0,
                            "deferred_count": len(actions_list),
                            "requested_actions": requested_actions,
                            "executed_actions": [],
                            "deferred_actions": requested_actions,
                            "stopped_early": True,
                            "checkpoint_reached": True,
                            "stop_reason": stop_reason,
                        }
                    break
            action_signature = canonical_action_signature(action_dict)
            prediction = (
                ewm.predict_transition(pre_state, action_signature)
                if ewm_enabled else None
            )
            payload = self._execute_one_action(action_dict)
            if not payload.get("executed"):
                if not executed_payloads:
                    payload.update({
                        "requested_count": len(actions_list),
                        "executed_count": 0,
                        "deferred_count": len(actions_list),
                        "requested_actions": requested_actions,
                        "executed_actions": [],
                        "deferred_actions": requested_actions,
                        "stopped_early": True,
                        "checkpoint_reached": False,
                    })
                    return payload
                stop_reason = payload.get("stop_reason") or "action_error"
                break

            post_valid = normalize_valid_actions(payload.get("valid_actions") or [])
            post_state = visible_state_signature(
                payload.get("grid") or self._last_grid,
                payload.get("level") or self._level_number,
                post_valid,
            )
            payload["pre_state_hash"] = pre_state
            payload["post_state_hash"] = post_state
            payload["valid_actions_changed"] = sorted(pre_valid) != sorted(post_valid)
            payload["prediction_mismatch"] = False
            observed_outcome = {
                "board_changed": bool(payload.get("board_changed")),
                "valid_actions_changed": bool(payload["valid_actions_changed"]),
                "level_completed": bool(payload.get("level_completed")),
                "game_over": bool(payload.get("game_over")),
                "run_complete": bool(payload.get("run_complete")),
            }
            if prediction is not None:
                expected = dict(prediction)
                actual = {"post_state": post_state, **observed_outcome}
                if expected != actual:
                    prediction_mismatch = True
                    payload["prediction_mismatch"] = True
                    if ewm_enabled:
                        ewm.record_prediction_mismatch(
                            tail_stopped=action_index + 1 < len(executable_actions)
                        )
            if ewm_enabled:
                ewm.observe_transition(
                    pre_state,
                    action_signature,
                    post_state,
                    observed_outcome,
                )
            executed_payloads.append(payload)
            if prediction_mismatch:
                stop_reason = "prediction_mismatch"
                break
            if payload.get("run_complete"):
                stop_reason = "run_complete"
                break
            if payload.get("game_over"):
                stop_reason = "game_over"
                break
            if payload.get("level_completed"):
                stop_reason = "level_completed"
                break
            if payload.get("valid_actions_changed"):
                valid_actions_changed = True
                stop_reason = "valid_actions_changed"
                break

        final_payload = dict(executed_payloads[-1])
        executed_actions = [item.get("action_display", "") for item in executed_payloads]
        deferred_actions = requested_actions[len(executed_payloads):]
        if stop_reason is None and deferred_actions:
            stop_reason = "action_call_checkpoint"
        final_payload.update({
            "requested_count": len(actions_list),
            "executed_count": len(executed_payloads),
            "deferred_count": len(deferred_actions),
            "requested_actions": requested_actions,
            "executed_actions": executed_actions,
            "deferred_actions": deferred_actions,
            "board_changed": any(bool(item.get("board_changed")) for item in executed_payloads),
            "stopped_early": len(executed_payloads) < len(actions_list),
            "checkpoint_reached": bool(deferred_actions),
            "prediction_mismatch": prediction_mismatch,
            "valid_actions_changed": valid_actions_changed or any(
                bool(item.get("valid_actions_changed")) for item in executed_payloads
            ),
            "transition_trace": [
                {
                    "pre_state_hash": item.get("pre_state_hash"),
                    "action": item.get("action_display"),
                    "post_state_hash": item.get("post_state_hash"),
                    "board_changed": bool(item.get("board_changed")),
                    "valid_actions_changed": bool(item.get("valid_actions_changed")),
                    "level_completed": bool(item.get("level_completed")),
                    "game_over": bool(item.get("game_over")),
                    "run_complete": bool(item.get("run_complete")),
                }
                for item in executed_payloads
            ],
            "history": list(self.history_entries[-30:]),
        })
        if stop_reason:
            final_payload["stop_reason"] = stop_reason
        if semantic_outcome_enabled and executed_actions:
            ewm.record_sequence_outcome(
                start_state,
                executed_actions,
                game_over=bool(final_payload.get("game_over")),
                level_progress=bool(final_payload.get("level_completed")),
                board_changed=bool(final_payload.get("board_changed")),
                run_complete=bool(final_payload.get("run_complete")),
                trace=[item.get("post_state_hash") for item in executed_payloads],
            )
        return final_payload

    def _execute_one_action(self, action_dict: Any) -> dict:
        """step_env callback — execute action(s) via env.step().

        Called by the agent's _handle_action closure when sandbox calls action().

        Args:
            arguments: dict with "actions" key containing list of action dicts.

        Returns:
            Payload dict with grid, valid_actions, levels_completed, etc.
        """
        if self.hard_deadline is not None and time.monotonic() >= self.hard_deadline:
            return {
                "executed": False,
                "error": "Global runtime deadline reached",
                "stop_reason": "global_deadline",
            }
        if self.action_count >= self.max_actions:
            return {
                "executed": False,
                "error": "Per-game action limit reached",
                "stop_reason": "action_limit",
            }
        if self.started_at > 0 and time.time() - self.started_at >= self.game_timeout:
            return {
                "executed": False,
                "error": "Per-game runtime limit reached",
                "stop_reason": "game_timeout",
            }

        try:
            # Import SDK types
            from arcengine import GameAction, GameState
            previous_completed = int(
                getattr(self._last_frame_raw, "levels_completed", 0) or 0
            )

            # Convert action to GameAction
            action_name = action_dict.get("action", "") if isinstance(action_dict, dict) else str(action_dict)
            action_data = {}
            model_action_data = {}

            if isinstance(action_dict, dict):
                supplied_data = {k: v for k, v in action_dict.items() if k != "action"}
                if action_name in ("ACTION6", "MOUSE"):
                    unexpected = set(supplied_data) - {"row", "col"}
                    if unexpected:
                        return {
                            "executed": False,
                            "error": (
                                "MOUSE accepts only row/col; unsupported fields: "
                                + ", ".join(sorted(unexpected))
                            ),
                        }
                    if "row" not in supplied_data or "col" not in supplied_data:
                        return {
                            "executed": False,
                            "error": "MOUSE requires both integer row and col",
                        }
                    row = supplied_data["row"]
                    col = supplied_data["col"]
                    if isinstance(row, bool) or not isinstance(row, int):
                        return {
                            "executed": False,
                            "error": "MOUSE row must be an integer (bool is not accepted)",
                        }
                    if isinstance(col, bool) or not isinstance(col, int):
                        return {
                            "executed": False,
                            "error": "MOUSE col must be an integer (bool is not accepted)",
                        }
                    rows = len(self._last_grid)
                    cols = len(self._last_grid[0]) if rows and self._last_grid[0] else 0
                    if not (0 <= row < rows and 0 <= col < cols):
                        return {
                            "executed": False,
                            "error": (
                                "MOUSE row/col out of bounds for current frame shape "
                                f"({rows}, {cols})"
                            ),
                        }
                    model_action_data = {"row": row, "col": col}
                    action_data = {"x": col, "y": row}
                else:
                    coordinate_keys = {"row", "col", "x", "y"}.intersection(supplied_data)
                    if coordinate_keys:
                        return {
                            "executed": False,
                            "error": "Coordinate fields are valid only for MOUSE actions",
                        }
                    action_data = supplied_data
                    model_action_data = dict(supplied_data)

            # Check if game is already in terminal state — refuse action
            try:
                from arcengine import GameState
                current_state = getattr(self._last_frame_raw, "state", None)
                if current_state == GameState.GAME_OVER or current_state == GameState.WIN:
                    return {
                        "executed": False,
                        "error": "Game is in terminal state, no action executed",
                        "game_over": current_state == GameState.GAME_OVER,
                        "run_complete": current_state == GameState.WIN,
                        "done": True,
                    }
            except ImportError:
                pass

            # Resolve GameAction from engine name or action ID
            game_action = None
            if isinstance(action_name, str) and action_name.startswith("ACTION"):
                try:
                    action_id = int(action_name.replace("ACTION", ""))
                    game_action = GameAction.from_id(action_id)
                except Exception:
                    pass
            elif action_name == "RESET":
                game_action = GameAction.RESET
            else:
                # Try by name
                try:
                    # Convert engine name back if needed
                    engine_name = action_name
                    if not engine_name.startswith("ACTION"):
                        engine_name = to_engine_action(action_name)
                    if engine_name.startswith("ACTION"):
                        action_id = int(engine_name.replace("ACTION", ""))
                        game_action = GameAction.from_id(action_id)
                except Exception:
                    pass

            if game_action is None:
                logger.warning("Cannot resolve GameAction from: %s", action_name)
                return {"executed": False, "error": f"Unknown action: {action_name}"}

            if game_action == GameAction.RESET:
                return {
                    "executed": False,
                    "error": (
                        "RESET is managed automatically after GAME_OVER and cannot "
                        "be requested by model-generated code"
                    ),
                    "stop_reason": "model_reset_rejected",
                }

            # Verify action is available (Tufa-style validation)
            try:
                available_ids = self._last_frame_raw.available_actions if self._last_frame_raw else []
                if game_action.value not in available_ids:
                    logger.warning("Action %s not in available_actions %s", action_name, available_ids)
                    return {"executed": False, "error": f"Action {action_name} not available"}
            except Exception as exc:
                logger.warning("Cannot verify available actions for %s: %s", action_name, exc)
                return {
                    "executed": False,
                    "error": f"Could not verify available actions: {exc}",
                }

            # Execute — data is passed directly to env.step(data=...)
            result_raw = self.env.step(
                game_action,
                data=action_data,
                reasoning={"strategy": "codegen_v17", "step": self.action_count},
            )

            # Handle None return (game may be in terminal state)
            if result_raw is None:
                logger.warning("env.step() returned None for action %s", action_name)
                return {
                    "executed": False,
                    "error": "env.step() returned None",
                    "done": True,
                }

            self._last_frame_raw = result_raw
            self.action_count += 1

            # Extract results
            new_grid = self._grid_from_state()
            new_level = self._level_from_state()
            self._last_grid = new_grid
            self._level_number = new_level

            # Get valid actions
            available = []
            try:
                available = self._last_frame_raw.available_actions
            except Exception:
                pass
            valid_actions = normalize_valid_actions(available)

            # Get game state
            game_state = getattr(self._last_frame_raw, "state", None)
            is_game_over = game_state == GameState.GAME_OVER if game_state is not None else False
            is_win = game_state == GameState.WIN if game_state is not None else False
            levels_completed = int(getattr(self._last_frame_raw, "levels_completed", 0) or 0)
            win_levels = int(getattr(self._last_frame_raw, "win_levels", 0) or 0)
            level_delta = max(0, levels_completed - previous_completed)
            reward = (
                float(level_delta) / max(1.0, float(win_levels))
                if level_delta else 0.0
            )

            # Update agent
            self.agent.levels_completed = levels_completed
            self.agent.current_level = new_level
            self.agent.actions_taken = self.action_count
            self.agent._current_valid_actions = list(valid_actions)

            # Record history
            action_display = _format_action_display(action_name, action_data)
            self.history_entries.append({
                "action": action_display,
                "grid": new_grid,
                "level": new_level,
                "step": self.action_count,
                "valid_actions": list(valid_actions),
            })

            # Build payload
            board_changed = self.history_entries[-2]["grid"] != new_grid if len(self.history_entries) >= 2 else True

            payload = {
                "executed": True,
                "action_num": self.action_count,
                "level": new_level,
                "levels_completed": levels_completed,
                "score": levels_completed,
                "reward": reward,
                "state": getattr(game_state, "name", str(game_state) if game_state is not None else None),
                "valid_actions": valid_actions,
                "board_changed": board_changed,
                "grid": new_grid,
                "game_over": is_game_over,
                "run_complete": is_win,
                "level_completed": False,  # Will be detected by level change
                "done": is_game_over or is_win,
                "action_name": game_action.name,
                "action_data": model_action_data,
                "action_display": action_display,
                **self.timing_payload(),
            }

            # Detect level completion
            if len(self.history_entries) >= 2:
                prev_level = self.history_entries[-2].get("level", 1)
                if new_level > prev_level:
                    payload["level_completed"] = True

            self.history_entries[-1]["result"] = {
                key: value
                for key, value in payload.items()
                if key not in {"grid", "history", "transition_trace"}
            }

            return payload

        except Exception as e:
            logger.warning("step_env error: %s", str(e)[:300])
            return {"executed": False, "error": str(e)[:200]}

    def should_stop(self) -> bool:
        """Check if the game session should stop."""
        if self.hard_deadline is not None and time.monotonic() >= self.hard_deadline:
            return True
        # Time out
        if time.time() - self.started_at > self.game_timeout:
            return True
        # Action limit
        if self.action_count >= self.max_actions:
            return True
        # Check game state
        try:
            from arcengine import GameState
            game_state = getattr(self._last_frame_raw, "state", None)
            if game_state == GameState.WIN:
                return True
        except ImportError:
            pass
        return False

    def is_game_over_state(self) -> bool:
        """Check if current state is GAME_OVER."""
        try:
            from arcengine import GameState
            return getattr(self._last_frame_raw, "state", None) == GameState.GAME_OVER
        except ImportError:
            return False

    def _execute_auto_reset(self) -> bool:
        """Auto-RESET after GAME_OVER (if not already resetting)."""
        try:
            from arcengine import GameAction, GameState
            previous_grid = self._last_grid
            previous_terminal = (
                dict(self.agent._pending_terminal_result)
                if isinstance(
                    getattr(self.agent, "_pending_terminal_result", None),
                    dict,
                )
                else dict(self.agent._last_action_result)
                if isinstance(getattr(self.agent, "_last_action_result", None), dict)
                else {}
            )
            result = self.env.step(
                GameAction.RESET,
                data={},
                reasoning={"reason": "auto-reset after GAME_OVER"},
            )
            # Check for None return (env.step may return None on error)
            if result is None:
                logger.warning("Auto-RESET returned None for %s", self.game_id)
                return False
            self._last_frame_raw = result
            self.action_count += 1
            self._last_grid = self._grid_from_state()
            self._level_number = self._level_from_state()
            levels_completed = int(getattr(result, "levels_completed", 0) or 0)
            valid_actions = normalize_valid_actions(
                getattr(result, "available_actions", []) or []
            )
            game_state = getattr(result, "state", None)
            reset_payload = {
                "executed": True,
                "action_num": self.action_count,
                "level": self._level_number,
                "levels_completed": levels_completed,
                "score": levels_completed,
                "reward": 0.0,
                "state": getattr(game_state, "name", str(game_state) if game_state is not None else None),
                "valid_actions": valid_actions,
                "board_changed": previous_grid != self._last_grid,
                "grid": self._last_grid,
                "game_over": game_state == GameState.GAME_OVER,
                "run_complete": game_state == GameState.WIN,
                "level_completed": False,
                "done": game_state in (GameState.GAME_OVER, GameState.WIN),
                "action_name": "RESET",
                "action_data": {},
                "action_display": "RESET",
                "requested_count": 1,
                "executed_count": 1,
                "deferred_count": 0,
                "requested_actions": ["RESET"],
                "executed_actions": ["RESET"],
                "deferred_actions": [],
                "stopped_early": False,
                "checkpoint_reached": False,
                "stop_reason": "reset_after_game_over",
                **self.timing_payload(),
            }
            self.history_entries.append({
                "action": "RESET",
                "grid": self._last_grid,
                "level": self._level_number,
                "step": self.action_count,
                "valid_actions": list(valid_actions),
                "result": {
                    key: value for key, value in reset_payload.items() if key != "grid"
                },
            })
            if _env_flag("ARC_BOUNDARY_STATE_SYNC", True):
                self.agent._previous_terminal_result = previous_terminal
                self.agent._pending_terminal_result = None
                self.agent._last_action_result = CodeGenAgent._compact_action_result(reset_payload)
                self.agent.levels_completed = levels_completed
                self.agent.current_level = self._level_number
                self.agent.actions_taken = self.action_count
                self.agent._current_valid_actions = list(valid_actions)
                self.agent._last_step_summary = {
                    "start_action_num": self.action_count,
                    "end_action_num": self.action_count,
                    "executed_count": 1,
                    "executed_actions": ["RESET"],
                    "level": self._level_number,
                    "level_transition": False,
                    "run_complete": False,
                    "game_over": False,
                    "board_changed": previous_grid != self._last_grid,
                    "stop_reason": "reset_after_game_over",
                }
                self.agent._sync_runtime_history(self.history_entries)
            logger.info("Auto-RESET executed (game=%s, action=%d)", self.game_id, self.action_count)
            return True
        except Exception as e:
            logger.warning("Auto-RESET failed for %s: %s", self.game_id, e)
            return False

    def play(self) -> dict:
        """Main game play loop."""
        self.started_at = time.time()
        self.seed_initial_history()

        while not self.should_stop():
            # Check for GAME_OVER → auto-RESET
            if self.is_game_over_state():
                last_action = self.history_entries[-1]["action"] if self.history_entries else ""
                if last_action != "RESET":
                    if self._execute_auto_reset():
                        continue
                    else:
                        break

            # Get current state
            current_grid = self._last_grid
            valid_actions = engine_action_names(self.env)
            self.agent.levels_completed = int(
                getattr(self._last_frame_raw, "levels_completed", 0) or 0
            )
            self.agent.current_level = self._level_number
            self.agent.actions_taken = self.action_count
            self.agent._current_valid_actions = list(valid_actions)

            remaining_limits = [
                self.game_timeout - (time.time() - self.started_at),
            ]
            if self.hard_deadline is not None:
                remaining_limits.append(self.hard_deadline - time.monotonic())
            remaining = max(0.1, min(remaining_limits))
            self.agent.llm.config.request_timeout = min(
                self.agent.llm.config.request_timeout,
                remaining,
            )

            # Call agent
            if _env_flag("ARC_EXACT_RUNTIME_HISTORY", True):
                self.agent._sync_runtime_history(self.history_entries)
            result = self.agent.analyze(
                state_path="",
                action_num=self.action_count,
                valid_actions=valid_actions,
                step_env=self.step_env,
                current_grid=current_grid,
                should_stop=self.should_stop,
            )

            if result is None or result.retryable_failure:
                logger.warning("Agent returned retryable failure, waiting 1s")
                time.sleep(1)
                continue

        # Game done
        elapsed = time.time() - self.started_at
        levels_completed = self.agent.levels_completed
        self.agent._games_completed += 1

        try:
            from arcengine import GameState
            game_state = getattr(self._last_frame_raw, "state", None)
            run_complete = game_state == GameState.WIN
            game_over = game_state == GameState.GAME_OVER
        except ImportError:
            run_complete = False
            game_over = False

        if run_complete:
            status = "win"
        elif self.hard_deadline is not None and time.monotonic() >= self.hard_deadline:
            status = "global_deadline"
        elif elapsed >= self.game_timeout:
            status = "game_timeout"
        elif self.action_count >= self.max_actions:
            status = "action_limit"
        elif game_over:
            status = "game_over"
        else:
            status = "stopped"
        if hasattr(self.agent, "_stop_reason_counts"):
            self.agent._stop_reason_counts[status] += 1

        return {
            "game_id": self.game_id,
            "levels_completed": levels_completed,
            "actions_taken": self.action_count,
            "elapsed_seconds": round(elapsed, 2),
            "status": status,
            "run_complete": run_complete,
            "game_over": game_over,
            "agent_stats": self.agent.get_stats(),
        }


def _clone_agent_for_game(prototype: CodeGenAgent) -> CodeGenAgent:
    """Create an isolated per-game agent that shares only the vLLM endpoint."""
    source = prototype.llm.config
    llm_config = LLMConfig(
        model_path=source.model_path,
        max_output_tokens=source.max_output_tokens,
        request_timeout=source.request_timeout,
        temperature=source.temperature,
        top_p=source.top_p,
        context_window=source.context_window,
        local_files_only=source.local_files_only,
        mode=source.mode,
        vllm_base_url=source.vllm_base_url,
        vllm_model_name=source.vllm_model_name,
    )
    agent = CodeGenAgent(
        llm_config=llm_config,
        max_tool_steps=prototype.max_tool_steps,
        sandbox_timeout=prototype.sandbox_timeout,
        game_timeout=prototype.game_timeout,
        max_output_tokens=prototype.max_output_tokens,
        temperature=prototype.temperature,
    )
    agent.llm._active_mode = prototype.llm._active_mode
    if prototype.llm._active_mode == "vllm":
        agent.llm.loaded = True
    return agent


# ===========================================================================
# 11. MAIN ENTRY POINT
# ===========================================================================

def run_games(
    agent: CodeGenAgent = None,
    llm_config: LLMConfig = None,
    game_timeout: int = GAME_TIMEOUT,
    max_actions: int = 15000,
    output_path: str = "submission.parquet",
    environments_dir: str = None,
) -> dict:
    """Main game runner loop for the ARC-AGI-3 competition."""
    logger.info("=" * 60)
    logger.info("ARC-AGI-3 CodeGenAgent v17 - Starting Game Runner")
    logger.info("=" * 60)

    # Create agent if not provided
    if agent is None:
        agent = CodeGenAgent(llm_config=llm_config, game_timeout=game_timeout)

    # Pre-load model (or detect vLLM mode)
    logger.info("Pre-loading LLM model...")
    load_ok = agent.llm.load()
    if not load_ok:
        logger.error("LLM model load failed; refusing to run without inference")
        raise RuntimeError(
            "LLM model not available; vLLM setup or model discovery failed"
        )
    active_mode = agent.llm._active_mode or "unknown"
    logger.info("LLM model ready (mode=%s)", active_mode)

    # Try to import ARC-AGI SDK
    try:
        from arc_agi import Arcade, OperationMode
        from arcengine import ActionInput, FrameData, GameAction, GameState
        logger.info("ARC-AGI SDK found, using full integration")
    except ImportError as exc:
        raise RuntimeError(
            "ARC-AGI SDK is required; refusing to run a synthetic fallback"
        ) from exc

    return _run_with_sdk(agent, game_timeout, max_actions, output_path, environments_dir)


def _normalize_arc_base_url(base_url: str) -> str:
    """Normalize the SDK base before it appends its own /api paths."""
    return str(base_url or "").strip().rstrip("/")


def _wait_for_gateway(base_url: str, timeout_s: float = 600.0) -> None:
    """Wait for the Kaggle competition gateway to become ready."""
    from urllib.request import urlopen
    from urllib.error import URLError

    base_url = _normalize_arc_base_url(base_url)
    deadline = time.monotonic() + timeout_s
    last_error = ""
    while time.monotonic() < deadline:
        try:
            with urlopen(f"{base_url}/api/games", timeout=10) as response:
                if response.status < 500:
                    logger.info("Gateway ready at %s", base_url)
                    return
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(5)
    raise RuntimeError(f"Kaggle gateway did not become ready: {last_error}")


def _summarize_latency_samples(samples: list) -> dict:
    """Summarize finite, non-negative request latencies using nearest ranks."""
    values = sorted(
        float(value)
        for value in samples
        if isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) >= 0
    )
    if not values:
        return {
            "count": 0,
            "mean_seconds": 0.0,
            "p50_seconds": 0.0,
            "p95_seconds": 0.0,
            "max_seconds": 0.0,
        }

    def nearest_rank(fraction: float) -> float:
        index = max(0, min(len(values) - 1, math.ceil(fraction * len(values)) - 1))
        return values[index]

    return {
        "count": len(values),
        "mean_seconds": round(sum(values) / len(values), 3),
        "p50_seconds": round(nearest_rank(0.50), 3),
        "p95_seconds": round(nearest_rank(0.95), 3),
        "max_seconds": round(values[-1], 3),
    }


def _aggregate_run_metrics(results: list, *, n_games: int, wall_elapsed: float) -> dict:
    """Aggregate metrics emitted by isolated per-game agents."""
    status_counts = dict(sorted(Counter(str(r.get("status", "unknown")) for r in results).items()))
    total_actions = sum(int(r.get("actions_taken", 0) or 0) for r in results)
    total_levels = sum(int(r.get("levels_completed", 0) or 0) for r in results)
    total_game_time = sum(float(r.get("elapsed_seconds", 0) or 0) for r in results)
    total_llm_calls = sum(
        int((r.get("agent_stats") or {}).get("total_llm_calls", 0) or 0)
        for r in results
    )
    total_sandbox_calls = sum(
        int((r.get("agent_stats") or {}).get("total_sandbox_calls", 0) or 0)
        for r in results
    )
    total_confirmed_actions = sum(
        int((r.get("agent_stats") or {}).get("total_actions", 0) or 0)
        for r in results
    )
    latency_samples = [
        float(sample)
        for result in results
        for sample in (result.get("agent_stats") or {}).get("llm_latency_samples", [])
    ]

    def aggregate_numeric_map(section: str, keys: tuple) -> dict:
        return {
            key: sum(
                int(((result.get("agent_stats") or {}).get(section) or {}).get(key, 0) or 0)
                for result in results
            )
            for key in keys
        }

    aggregate_stop_reasons = Counter()
    for result in results:
        counts = (result.get("agent_stats") or {}).get("stop_reason_counts") or {}
        for key, value in counts.items():
            aggregate_stop_reasons[str(key)] += int(value or 0)

    return {
        "n_games": int(n_games),
        "completed": len(results),
        "wins": int(status_counts.get("win", 0)),
        "status_counts": status_counts,
        "total_actions": total_actions,
        "total_levels": total_levels,
        "total_time": round(total_game_time, 2),
        "wall_time": round(float(wall_elapsed), 2),
        "avg_time_per_game": round(total_game_time / max(int(n_games), 1), 2),
        "avg_actions_per_game": round(total_actions / max(int(n_games), 1), 1),
        "total_llm_calls": total_llm_calls,
        "total_sandbox_calls": total_sandbox_calls,
        "confirmed_environment_actions": total_confirmed_actions,
        "llm_latency": _summarize_latency_samples(latency_samples),
        "executable_world_model": aggregate_numeric_map(
            "executable_world_model", EWM_TELEMETRY_KEYS
        ),
        "behavior_telemetry": aggregate_numeric_map(
            "behavior_telemetry", BEHAVIOR_TELEMETRY_KEYS
        ),
        "continuation": aggregate_numeric_map(
            "continuation", CONTINUATION_TELEMETRY_KEYS
        ),
        "memory": aggregate_numeric_map("memory", MEMORY_TELEMETRY_KEYS),
        "stop_reason_counts": dict(sorted(aggregate_stop_reasons.items())),
        "agent_stats": {
            "total_llm_calls": total_llm_calls,
            "total_sandbox_calls": total_sandbox_calls,
            "total_actions": total_confirmed_actions,
        },
    }


def _run_with_sdk(
    agent: CodeGenAgent,
    game_timeout: int,
    max_actions: int,
    output_path: str,
    environments_dir: str,
) -> dict:
    """Run games using the ARC-AGI SDK (Kaggle / full mode)."""
    run_wall_started = time.monotonic()
    from arc_agi import Arcade, OperationMode
    from arcengine import ActionInput, FrameData, GameAction, GameState

    os.environ.setdefault("ONLY_RESET_LEVELS", "true")

    # Determine operation mode
    is_kaggle_rerun = _competition_rerun_requested()
    previous_submission_signature = (
        _submission_file_signature(output_path) if is_kaggle_rerun else None
    )
    if is_kaggle_rerun:
        op_mode = _competition_operation_mode(OperationMode)
        arc_base_url = _normalize_arc_base_url(
            os.getenv("ARC_BASE_URL", "http://gateway:8001")
        )
        envs_dir = ""
        logger.info("Running competition rerun through COMPETITION mode (gateway: %s)", arc_base_url)
    else:
        op_mode = OperationMode.OFFLINE
        envs_dir = environments_dir or os.getenv(
            "ARC_ENVIRONMENTS_DIR",
            "/kaggle/input/competitions/arc-prize-2026-arc-agi-3/environment_files"
        )
        arc_base_url = None
        logger.info("Running in OFFLINE mode (env_dir: %s)", envs_dir)

    recordings_dir = os.getenv("ARC_RECORDINGS_DIR", "/kaggle/working/recordings")

    # Wait for gateway in competition mode
    if is_kaggle_rerun and arc_base_url:
        _wait_for_gateway(arc_base_url)

    # Create Arcade instance
    try:
        arcade_kwargs = {
            "operation_mode": op_mode,
            "environments_dir": envs_dir,
            "recordings_dir": recordings_dir,
        }
        if arc_base_url:
            arcade_kwargs["arc_base_url"] = arc_base_url
        arcade = Arcade(**arcade_kwargs)
    except Exception as e:
        logger.error("Failed to create Arcade: %s", e)
        return {"error": str(e)}

    # Get game list
    try:
        card_id = arcade.create_scorecard(tags=["codegen_v17"])
        game_infos = arcade.available_environments
    except Exception as e:
        logger.error("Failed to get environments: %s", e)
        return {"error": str(e)}

    n_games = len(game_infos)
    concurrency = max(1, int(os.getenv("ARC_CONCURRENCY", str(CONCURRENCY))))
    total_runtime = max(
        1.0,
        float(os.getenv("ARC_TOTAL_RUNTIME_SECONDS", str(TOTAL_RUNTIME_SECONDS))),
    )
    notebook_started_at = float(
        os.getenv("ARC_NOTEBOOK_STARTED_MONOTONIC", str(time.monotonic()))
    )
    hard_deadline = _runtime_deadline(notebook_started_at, total_runtime)
    finalization_deadline = _submission_finalization_deadline(
        hard_deadline,
        grace_seconds=float(os.getenv("ARC_FINALIZATION_GRACE_SECONDS", "900")),
    )
    remaining_runtime = max(1.0, hard_deadline - time.monotonic())
    effective_game_timeout = _effective_game_timeout(
        game_timeout,
        remaining_runtime,
        n_games,
        concurrency,
    )
    logger.info(
        "Found %d games to play (concurrency=%d, remaining_runtime=%.0fs, game_timeout=%.0fs)",
        n_games, concurrency, remaining_runtime, effective_game_timeout,
    )

    results = []
    submission_data = []

    prepared_games = []
    indexed_results = []
    for game_idx, game_info in enumerate(game_infos):
        game_id = game_info.game_id
        try:
            env = arcade.make(game_id, scorecard_id=card_id)
        except Exception as e:
            logger.error("Failed to create env for %s: %s", game_id, e)
            indexed_results.append((game_idx, {"game_id": game_id, "error": str(e), "levels_completed": 0, "actions_taken": 0, "status": "error"}))
            continue
        if env is None:
            logger.error("Environment is None for %s", game_id)
            indexed_results.append((game_idx, {"game_id": game_id, "error": "None env", "levels_completed": 0, "actions_taken": 0, "status": "error"}))
            continue
        try:
            frame_raw = env.observation_space
        except Exception as e:
            logger.error("Failed to get initial state for %s: %s", game_id, e)
            indexed_results.append((game_idx, {"game_id": game_id, "error": str(e), "levels_completed": 0, "actions_taken": 0, "status": "error"}))
            continue
        prepared_games.append((game_idx, game_id, env, frame_raw))

    def play_one(game_idx, game_id, env, frame_raw):
        logger.info("[%d/%d] Starting game: %s", game_idx + 1, n_games, game_id)
        game_agent = _clone_agent_for_game(agent)
        game_agent.reset_game(game_id)

        session = GameSession(
            agent=game_agent,
            env=env,
            game_id=game_id,
            max_actions=max_actions,
            game_timeout=effective_game_timeout,
            hard_deadline=hard_deadline,
        )
        session._last_frame_raw = frame_raw

        try:
            result = session.play()
        except Exception as e:
            logger.error("Game session error for %s: %s", game_id, e)
            traceback.print_exc()
            result = {
                "game_id": game_id,
                "levels_completed": game_agent.levels_completed,
                "actions_taken": session.action_count,
                "elapsed_seconds": round(time.time() - session.started_at, 2) if session.started_at else 0,
                "status": "error",
                "agent_stats": game_agent.get_stats(),
            }
        return game_idx, result

    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="arc-game") as pool:
        futures = {
            pool.submit(play_one, game_idx, game_id, env, frame_raw): game_idx
            for game_idx, game_id, env, frame_raw in prepared_games
        }
        for future in as_completed(futures):
            game_idx = futures[future]
            try:
                indexed_results.append(future.result())
            except Exception as exc:
                game_id = game_infos[game_idx].game_id
                logger.error("Unhandled worker error for %s: %s", game_id, exc)
                indexed_results.append((game_idx, {
                    "game_id": game_id,
                    "error": str(exc),
                    "levels_completed": 0,
                    "actions_taken": 0,
                    "status": "error",
                }))
            if time.monotonic() >= hard_deadline:
                for pending in futures:
                    pending.cancel()

    for game_idx, result in sorted(indexed_results):
        results.append(result)
        submission_data.append({
            "game_id": result.get("game_id", game_infos[game_idx].game_id),
            "actions": result.get("actions_taken", 0),
            "levels_completed": result.get("levels_completed", 0),
        })

        logger.info(
            "[%d/%d] Game %s done: levels=%d, actions=%d, time=%.1fs, status=%s",
            game_idx + 1, n_games, result.get("game_id", game_infos[game_idx].game_id),
            result.get("levels_completed", 0),
            result.get("actions_taken", 0),
            result.get("elapsed_seconds", 0),
            result.get("status", "?"),
        )

    # Close scorecard
    try:
        arcade.close_scorecard(card_id)
    except Exception as exc:
        if is_kaggle_rerun:
            raise RuntimeError(f"Competition scorecard close failed: {exc}") from exc
        logger.warning("Failed to close offline scorecard: %s", exc)

    if is_kaggle_rerun:
        errored = [r.get("game_id", "unknown") for r in results if r.get("status") == "error"]
        if len(results) != n_games or errored:
            raise RuntimeError(
                "Competition run did not finish every environment cleanly: "
                f"results={len(results)}/{n_games}, errored={errored[:10]}"
            )

    # Generate submission parquet
    # IMPORTANT: In competition rerun mode, the Kaggle gateway sidecar
    # automatically generates the real submission.parquet with RHAE scores.
    # We should NOT overwrite it. Only write a placeholder in non-submission mode.
    if not is_kaggle_rerun:
        _generate_submission(submission_data, output_path)
    else:
        logger.info(
            "Competition rerun mode: waiting for the gateway-generated submission.parquet"
        )
        observed_signature = _wait_for_submission_file(
            output_path,
            previous_signature=previous_submission_signature,
            hard_deadline=finalization_deadline,
            timeout_s=60.0,
        )
        validated_submission = _validate_submission_file(
            output_path,
            previous_signature=previous_submission_signature,
        )
        logger.info(
            "Competition submission validated: rows=%d columns=%s size=%d sha256=%s",
            len(validated_submission),
            list(validated_submission.columns),
            observed_signature[0],
            observed_signature[2][:12],
        )

    summary = _aggregate_run_metrics(
        results,
        n_games=n_games,
        wall_elapsed=time.monotonic() - run_wall_started,
    )

    logger.info("=" * 60)
    logger.info("GAME RUNNER SUMMARY")
    logger.info(
        "Games: %d | Wins: %d | Levels: %d | Actions: %d | Wall: %.1fs | Statuses: %s",
        n_games,
        summary["wins"],
        summary["total_levels"],
        summary["total_actions"],
        summary["wall_time"],
        summary["status_counts"],
    )
    logger.info("=" * 60)

    return summary


def _generate_submission(submission_data: List[dict], output_path: str) -> None:
    """Generate a placeholder submission.parquet for commit phase.

    In competition rerun mode, the Kaggle gateway sidecar generates the real
    submission.parquet with RHAE scores. This function only runs in non-submission
    mode (commit / offline) to produce a valid placeholder file.
    """
    try:
        import pandas as pd
        pd.DataFrame(
            [["1_0", "1", True, 1]],
            columns=["row_id", "game_id", "end_of_game", "score"],
        ).to_parquet(output_path, index=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to generate required parquet submission: {exc}") from exc
    logger.info("Offline placeholder parquet written to %s", output_path)


def main():
    """Main entry point for running the agent.

    Environment variables:
        ARC_MODEL_PATH: Override model path (default: auto-detect on Kaggle)
        ARC_COMPETITION_MODE: Set to "true" for online/competition mode
        ARC_ENVIRONMENTS_DIR: Path to environment files
        ARC_MAX_OUTPUT_TOKENS: Override max output tokens
        ARC_LLM_REQUEST_TIMEOUT: Override the per-request vLLM timeout in seconds
        ARC_TEMPERATURE: Override temperature
        ARC_GAME_TIMEOUT: Override per-game timeout in seconds
        ARC_SANDBOX_TIMEOUT: Override sandbox timeout in seconds
        ARC_MAX_TOOL_STEPS: Override max tool steps per turn
        ARC_LLM_MODE: LLM mode - "vllm", "transformers", or "auto" (default: "auto")
        ARC_VLLM_BASE_URL: vLLM server base URL (default: "http://127.0.0.1:1234/v1")
        ARC_VLLM_MODEL_NAME: vLLM model name (default: "vrfai/Qwen3.6-27B-FP8")
    """
    llm_config = LLMConfig(
        model_path=os.getenv("ARC_MODEL_PATH", ""),
        max_output_tokens=int(os.getenv("ARC_MAX_OUTPUT_TOKENS", str(MAX_OUTPUT_TOKENS))),
        request_timeout=float(os.getenv("ARC_LLM_REQUEST_TIMEOUT", str(LLM_REQUEST_TIMEOUT))),
        temperature=float(os.getenv("ARC_TEMPERATURE", str(TEMPERATURE))),
        context_window=int(os.getenv("ARC_CONTEXT_WINDOW", str(CONTEXT_WINDOW))),
        mode=os.getenv("ARC_LLM_MODE", "auto"),
        vllm_base_url=os.getenv("ARC_VLLM_BASE_URL", "http://127.0.0.1:1234/v1"),
        vllm_model_name=os.getenv("ARC_VLLM_MODEL_NAME", "vrfai/Qwen3.6-27B-FP8"),
    )

    game_timeout = int(os.getenv("ARC_GAME_TIMEOUT", str(GAME_TIMEOUT)))
    sandbox_timeout = int(os.getenv("ARC_SANDBOX_TIMEOUT", str(SANDBOX_TIMEOUT)))
    max_tool_steps = int(os.getenv("ARC_MAX_TOOL_STEPS", str(MAX_TOOL_STEPS)))
    output_path = os.getenv("ARC_OUTPUT_PATH", "submission.parquet")
    environments_dir = os.getenv("ARC_ENVIRONMENTS_DIR")

    agent = CodeGenAgent(
        llm_config=llm_config,
        max_tool_steps=max_tool_steps,
        sandbox_timeout=sandbox_timeout,
        game_timeout=game_timeout,
        max_output_tokens=llm_config.max_output_tokens,
        temperature=llm_config.temperature,
    )

    summary = run_games(
        agent=agent,
        game_timeout=game_timeout,
        output_path=output_path,
        environments_dir=environments_dir,
    )

    logger.info("Final summary: %s", json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__" and not _env_flag("ARC_NOTEBOOK_EMBEDDED", False):
    main()

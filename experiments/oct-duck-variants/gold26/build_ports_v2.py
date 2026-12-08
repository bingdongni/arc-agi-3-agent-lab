# ARC3_PORTS v2 builder: KV CPU offload (OffloadingConnector, 80 GiB CPU tier)
# + stream raise 14 -> 20 on both the server (VLLM_MAX_NUM_SEQS) and the
# harness gate (ARC3_MAX_ACTIVE_STREAMS), on top of the v1 notebook.
# Rationale for the raise: our demo log shows 125-180 tok/s AGGREGATE
# generation at batch 14 - the GPU idles between turns, so extra concurrent
# games convert idle time instead of stealing decode rate; 20 x ~50k average
# contexts = 1.0M tokens stays under the bare 1.417M GPU pool even in the
# offload-fallback state; per-game live share goes 9h*14/110=69min ->
# 9h*20/110=98min. FS tier and MAX_NUM_BATCHED_TOKENS stay untouched:
# the CPU tier already exceeds total demand, and the batched-tokens knob
# interacts with CUDA graph capture and MTP - next lever, separately measured.
# Produces notebook-ports2/arc3-ports.ipynb (same kernel id -> new version on push).
import json
import shutil
import sys
from pathlib import Path

GOLD26 = Path(__file__).resolve().parent
SRC = GOLD26 / "notebook-ports" / "arc3-ports.ipynb"
DST = GOLD26 / "notebook-ports2"
SETUP_REF = GOLD26.parent / "_ports_out1" / "merge-setup-command.sh"

# ---- setup-command edits (applied by cell 12 at runtime, exactly-once asserted) ----
EDIT_A = (
    "VLLM_KV_CACHE_MEMORY_BYTES = 0",
    "VLLM_KV_CACHE_MEMORY_BYTES = 0\nVLLM_KV_OFFLOAD_GIB = 80",
)
EDIT_B = (
    "    if VLLM_KV_CACHE_MEMORY_BYTES > 0:\n"
    "        cmd += ['--kv-cache-memory-bytes', str(VLLM_KV_CACHE_MEMORY_BYTES)]",
    "    if VLLM_KV_CACHE_MEMORY_BYTES > 0:\n"
    "        cmd += ['--kv-cache-memory-bytes', str(VLLM_KV_CACHE_MEMORY_BYTES)]\n"
    "    if VLLM_KV_OFFLOAD_GIB > 0:\n"
    "        cmd += ['--kv-transfer-config', json.dumps({\n"
    "            'kv_connector': 'OffloadingConnector',\n"
    "            'kv_role': 'kv_both',\n"
    "            'kv_connector_extra_config': {\n"
    "                'cpu_bytes_to_use': int(VLLM_KV_OFFLOAD_GIB) * 1024**3,\n"
    "            },\n"
    "        })]",
)
# WATCHDOG_SCRIPT_TEXT is one escaped single-quoted literal inside the setup
# file; these values therefore hold the file's literal two-character \n and \'
# sequences (backslash+n, backslash+quote), not real newlines/quotes.
EDIT_C1 = (
    "def run_watchdog() -> None:\\n    \\'\\'\\'Spawn the server, wait for it to exit, "
    "log the exit and start it again while that is allowed.\\'\\'\\'\\n    restart_count = 0",
    "def run_watchdog() -> None:\\n    \\'\\'\\'Spawn the server, wait for it to exit, "
    "log the exit and start it again while that is allowed.\\'\\'\\'\\n    global server_command\\n    restart_count = 0",
)
EDIT_C2 = (
    "            server_process = subprocess.Popen(\\n"
    "                server_command, stdout=server_log_handle, stderr=subprocess.STDOUT, text=True\\n"
    "            )",
    "            if restart_count and \\'--kv-transfer-config\\' in server_command:\\n"
    "                _kv_i = server_command.index(\\'--kv-transfer-config\\')\\n"
    "                server_command = server_command[:_kv_i] + server_command[_kv_i + 2:]\\n"
    "                log_event(\\'dropped --kv-transfer-config before this restart (KV CPU offload fallback)\\')\\n"
    "            server_process = subprocess.Popen(\\n"
    "                server_command, stdout=server_log_handle, stderr=subprocess.STDOUT, text=True\\n"
    "            )",
)
EDIT_C3 = (
    "        if not server_ready.exists():\\n"
    "            log_event(\\'server died before it was ready; not restarting\\')\\n"
    "            sys.exit(1)",
    "        if not server_ready.exists():\\n"
    "            if \\'--kv-transfer-config\\' in server_command:\\n"
    "                _kv_j = server_command.index(\\'--kv-transfer-config\\')\\n"
    "                server_command = server_command[:_kv_j] + server_command[_kv_j + 2:]\\n"
    "                restart_count += 1\\n"
    "                log_event(\\'server died before ready with KV offload on; retrying once without it\\')\\n"
    "                time.sleep(RESTART_DELAY_SECONDS)\\n"
    "                continue\\n"
    "            log_event(\\'server died before it was ready; not restarting\\')\\n"
    "            sys.exit(1)",
)
EDIT_D = ("VLLM_MAX_NUM_SEQS = 14", "VLLM_MAX_NUM_SEQS = 20")

EDITS = [EDIT_A, EDIT_B, EDIT_C1, EDIT_C2, EDIT_C3, EDIT_D]


def _pylit(s: str) -> str:
    """Double-quoted python literal whose value is exactly s.

    s may hold real newlines (EDIT_A/B/D values insert real lines into the
    setup file) or the watchdog file's literal two-character \\n and \\' plain
    sequences (EDIT_C1/C2/C3 values). Escaping backslashes first makes both
    cases faithful; this replaces all hand-escaping, which is how the quote
    level was previously lost.
    """
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r") + '"'


CELL12_PAIRS_SRC = "".join(
    "    (\n        " + _pylit(old) + ",\n        " + _pylit(new) + ",\n    ),\n"
    for old, new in EDITS
)

# ---- notebook-side edits ----
CELL12_ANCHOR = (
    "_cmd = _cmd.replace(_OLD, _NEW)\n"
    "print(f'merge: applied the single audited edit: {_OLD} -> {_NEW}'\n"
    "      ' (our MULTIMODAL_UPSCALE=10 grids are (64*10)^2 = 409600 px)')"
)
CELL12_ADD = (
    "\n"
    "# --- ARC3_PORTS v2 audited edits: KV CPU offload + stream raise ---------------\n"
    "# The 110-game competition run demands 4-6M live KV tokens against a\n"
    "# 1.417M-token GPU pool (19.69 GiB; ~14.85 KB/token of attention KV on this\n"
    "# hybrid model), a 3-4x oversubscription the 25-game demo never sees because\n"
    "# it sits at ~1.25M. A pinned-host CPU tier (OffloadingConnector, prompt\n"
    "# blocks only by default) extends the prefix cache off-GPU: 80 GiB is ~5.4M\n"
    "# more tokens, more than the whole submission demand, so gate-blocked games\n"
    "# resume their turn from the CPU tier instead of a full re-prefill.\n"
    "# Streams rise 14 -> 20 on both sides: our demo log shows only 125-180 tok/s\n"
    "# aggregate generation at batch 14, i.e. the GPU idles between turns, so the\n"
    "# extra concurrent games convert idle time instead of stealing decode rate;\n"
    "# 20 x ~50k average contexts = 1.0M tokens stays under the bare GPU pool even\n"
    "# in the fallback state, and per-game live share goes 9h*14/110=69min ->\n"
    "# 9h*20/110=98min. Two watchdog fallbacks cover the connector: a post-ready\n"
    "# crash drops the flag before the next restart, and a pre-ready crash retries\n"
    "# exactly once without it, so the worst case is the v1 platform, not a dead run.\n"
    "_edit_pairs_v2 = [\n" + CELL12_PAIRS_SRC + "]\n"
    "for _old, _new in _edit_pairs_v2:\n"
    "    _n = _cmd.count(_old)\n"
    "    assert _n == 1, f'v2 edit anchor count {_n} != 1 for {_old[:70]!r}'\n"
    "    _cmd = _cmd.replace(_old, _new)\n"
    "print('merge: applied 6 ARC3_PORTS v2 edits (KV CPU offload 80GiB + seqs/streams 20 + dual watchdog fallback)')\n"
)

CELL16_OLD = "demo_excluded_games = [] if TRUE_SUBMISSION else []"
CELL16_NEW = """# ARC3_PORTS v2 smoke config: the version-creation run plays only 5 games
# (stable winners m0r0/sb26, near-miss tu93, mouse-only vc33, mixed g50t) so the
# per-game budget scales to round(532*60*5/110) = 1451s and the run costs ~1.3h
# GPU instead of ~3h. TRUE_SUBMISSION ignores this list entirely (110 games).
demo_excluded_games = [] if TRUE_SUBMISSION else [
    'ar25', 'bp35', 'cd82', 'cn04', 'dc22', 'ft09', 'ka59', 'lf52', 'lp85',
    'ls20', 'r11l', 're86', 's5i5', 'sc25', 'sk48', 'sp80', 'su15', 'tn36',
    'tr87', 'wa30',
]"""

CELL4_OLD = "'ARC3_MAX_ACTIVE_STREAMS': 14"
CELL4_NEW = "'ARC3_MAX_ACTIVE_STREAMS': 20"


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    setup_ref = SETUP_REF.read_text(encoding="utf-8")

    # 0) every setup-command anchor hits exactly once in HIS real text
    for i, (old, _new) in enumerate(EDITS):
        n = setup_ref.count(old)
        assert n == 1, f"edit {i} anchor count {n} != 1 in reference setup command"
    print("setup-command anchors: 6/6 exactly-once in reference")

    # 0b) the generated cell block applies to the reference exactly like EDITS
    #     (single source of truth: cell literals are derived from EDITS, and
    #     this proves the derivation before the notebook is even written)
    ns = {"_cmd": setup_ref}
    exec(CELL12_ADD, ns)
    expected = setup_ref
    for old, new in EDITS:
        expected = expected.replace(old, new)
    assert ns["_cmd"] == expected, "generated cell block diverges from EDITS"
    print("generated cell-12 block: byte-identical application to EDITS (pre-check)")

    cells = nb["cells"]

    # 1) cell 4: harness gate streams 14 -> 20
    src4 = "".join(cells[4]["source"])
    assert src4.count(CELL4_OLD) == 1, "cell 4 anchor not found exactly once"
    src4 = src4.replace(CELL4_OLD, CELL4_NEW)
    cells[4]["source"] = src4.splitlines(keepends=True)

    # 2) cell 12: append the v2 edit block right after the v1 audited edit
    src12 = "".join(cells[12]["source"])
    assert src12.count(CELL12_ANCHOR) == 1, "cell 12 anchor not found exactly once"
    src12 = src12.replace(CELL12_ANCHOR, CELL12_ANCHOR + "\n" + CELL12_ADD)
    cells[12]["source"] = src12.splitlines(keepends=True)

    # 3) cell 16: smoke-5 exclusion list (submission path untouched)
    src16 = "".join(cells[16]["source"])
    assert src16.count(CELL16_OLD) == 1, "cell 16 anchor not found exactly once"
    src16 = src16.replace(CELL16_OLD, CELL16_NEW)
    cells[16]["source"] = src16.splitlines(keepends=True)

    # 4) cell 0: describe v2 in the About markdown
    src0 = "".join(cells[0]["source"])
    cells[0]["source"] = (
        src0.rstrip("\n")
        + "\n\n**v2 (2026-10-12):** KV CPU offload 80 GiB (OffloadingConnector) with "
        "dual watchdog fallback, streams 14->20 on server and gate, plus a 5-game "
        "smoke demo for version creation. Attack on the submission-mode KV "
        "oversubscription (110 games x 40-60k tokens vs the 1.417M-token GPU pool) "
        "that the 25-game demo cannot see.\n"
    ).splitlines(keepends=True)

    DST.mkdir(parents=True, exist_ok=True)
    (DST / "arc3-ports.ipynb").write_text(
        json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    shutil.copy(SRC.parent / "kernel-metadata.json", DST / "kernel-metadata.json")
    print(f"wrote {DST/'arc3-ports.ipynb'} (same kernel id -> new version on push)")


if __name__ == "__main__":
    sys.exit(main())

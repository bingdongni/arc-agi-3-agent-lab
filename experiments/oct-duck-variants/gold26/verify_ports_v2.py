# Full verification wall for ARC3_PORTS v2. Every check must pass before push.
import ast
import json
import sys
from pathlib import Path

GOLD26 = Path(__file__).resolve().parent
sys.path.insert(0, str(GOLD26))
from build_ports_v2 import EDITS, DST  # noqa: E402

REF = GOLD26.parent / "_ports_out1" / "merge-setup-command.sh"
NB = DST / "arc3-ports.ipynb"


def extract_python_body(text: str) -> str:
    start = text.index("<<'PYSETUP'\n") + len("<<'PYSETUP'\n")
    end = text.rindex("\nPYSETUP")
    return text[start:end]


def watchdog_source(body: str) -> str:
    tree = ast.parse(body)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "WATCHDOG_SCRIPT_TEXT":
                    return ast.literal_eval(node.value)
    raise AssertionError("WATCHDOG_SCRIPT_TEXT assignment not found")


def main() -> int:
    text = REF.read_text(encoding="utf-8")

    # [1] anchors + apply (6 edits: A offload var, B offload cmd, C1-C3 watchdog
    #     fallbacks, D seqs 14->20)
    for i, (old, new) in enumerate(EDITS):
        n = text.count(old)
        assert n == 1, f"edit {i}: anchor count {n} != 1"
        text = text.replace(old, new)
    print(f"[1] all {len(EDITS)} edits applied exactly-once to the real setup command")

    # [2] patched python body parses
    body = extract_python_body(text)
    ast.parse(body)
    print("[2] patched PYSETUP python body parses (ast)")

    # [3] patched watchdog compiles + contains both fallbacks
    wd = watchdog_source(body)
    compile(wd, "watchdog_patched.py", "exec")
    assert "global server_command" in wd
    assert wd.count("--kv-transfer-config") == 5, wd.count("--kv-transfer-config")
    assert "dropped --kv-transfer-config before this restart" in wd
    assert "retrying once without it" in wd
    assert wd.count("server_command = server_command[:") == 2
    print("[3] patched WATCHDOG_SCRIPT_TEXT compiles; both fallback paths present")

    # [4] notebook exists, parses, and every code cell is valid python
    nb = json.loads(NB.read_text(encoding="utf-8"))
    src_nb = json.loads((GOLD26 / "notebook-ports" / "arc3-ports.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 23, len(nb["cells"])
    assert len(src_nb["cells"]) == 23, len(src_nb["cells"])
    # cells this build touches; everything else must be byte-identical to the
    # v1 source that already produced the 52.31/49.30 draws on Kaggle
    touched = {0, 4, 12, 16}
    for i, (c_new, c_old) in enumerate(zip(nb["cells"], src_nb["cells"])):
        if i in touched:
            continue
        assert c_new == c_old, f"cell {i} differs from v1 source (untouched cell)"
    # each touched cell is EXACTLY the v1 cell with the builder's substitution
    # applied (cells 4/12/16 mix shell magics with python, so ast.parse is not
    # the invariant; byte-exactness of the transform is)
    from build_ports_v2 import (  # noqa: E402
        CELL4_NEW, CELL4_OLD, CELL12_ADD, CELL12_ANCHOR, CELL16_NEW, CELL16_OLD,
    )

    old4 = "".join(src_nb["cells"][4]["source"])
    assert "".join(nb["cells"][4]["source"]) == old4.replace(CELL4_OLD, CELL4_NEW)
    old12 = "".join(src_nb["cells"][12]["source"])
    assert "".join(nb["cells"][12]["source"]) == old12.replace(
        CELL12_ANCHOR, CELL12_ANCHOR + "\n" + CELL12_ADD
    )
    old16 = "".join(src_nb["cells"][16]["source"])
    assert "".join(nb["cells"][16]["source"]) == old16.replace(CELL16_OLD, CELL16_NEW)
    print("[4] built notebook: 23 cells; edits 4/12/16 are byte-exact transforms of v1; all others byte-identical")

    # [5] cell-12 escaping round-trip: exec the built block on the reference,
    #     result must be byte-identical to the direct application of EDITS
    src12 = "".join(nb["cells"][12]["source"])
    i0 = src12.index("# --- ARC3_PORTS v2 audited edits")
    end_marker = (
        "print('merge: applied 6 ARC3_PORTS v2 edits "
        "(KV CPU offload 80GiB + seqs/streams 20 + dual watchdog fallback)')"
    )
    j0 = src12.index(end_marker) + len(end_marker)
    ns = {"_cmd": REF.read_text(encoding="utf-8")}
    exec(src12[i0:j0], ns)
    assert ns["_cmd"] == text, "notebook-cell edits diverge from verified edits"
    print("[5] notebook cell-12 escaping round-trip: byte-identical to verified edits")

    # [6] cell 16 smoke list + submission-path integrity
    src16 = "".join(nb["cells"][16]["source"])
    assert src16.count("'tr87', 'wa30'") == 1
    assert "demo_excluded_games = [] if TRUE_SUBMISSION else [" in src16
    for must in [
        "bm.solver.concurrency = 120",
        "bm.solver.max_runtime_s_per_game = 532*60",
        "bm.n_passes = 1",
    ]:
        assert must in src16, must
    print("[6] smoke-5 exclusion present; submission overrides untouched")

    # [7] stream raise landed on BOTH sides and nothing kept 14
    src4 = "".join(nb["cells"][4]["source"])
    assert "'ARC3_MAX_ACTIVE_STREAMS': 20" in src4, "cell 4 gate not raised to 20"
    assert "'ARC3_MAX_ACTIVE_STREAMS': 14" not in src4, "cell 4 still has a 14 gate"
    assert ns["_cmd"].count("VLLM_MAX_NUM_SEQS = 20") == 1
    assert "VLLM_MAX_NUM_SEQS = 14" not in ns["_cmd"]
    print("[7] streams raised to 20 on both harness gate and server seqs")

    # [8] metadata copied unchanged (same kernel id -> new version)
    meta = json.loads((DST / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "bingdongni/arc3-ports"
    assert meta["enable_gpu"] and not meta["enable_internet"]
    assert meta["model_sources"] == [
        "lordhansolo/qwen3-8-flash-next-mixed-nvfp4-fp8/PyTorch/hf-mixed-mtp-nvfp4/1"
    ]
    print("[8] kernel metadata: same id, gpu on, internet off, model source intact")

    # [9] v1 pixel-cap edit still present exactly once as the _OLD/_NEW pair
    #     in cell 12 (applied at runtime; only the pair should appear)
    src12_full = "".join(nb["cells"][12]["source"])
    assert src12_full.count("VLLM_IMAGE_MAX_PIXELS = 65536") == 1
    assert src12_full.count("VLLM_IMAGE_MAX_PIXELS = 409600") == 1
    print("[9] v1 pixel-cap edit intact; no collateral changes to cell 12")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build auditable ARC-GOLD Kaggle notebooks from the frozen Duck template.

Every safety-critical rewrite is exact and count-checked.  A changed upstream
template therefore fails the build instead of silently dropping the SDK pin,
runtime reserve, or target clamp.
"""
import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
SRC_NB = (
    WORKSPACE_ROOT
    / ".research"
    / "arc3_2026_sources"
    / "duck-harness"
    / "taaf-duck-harness-kaggle-share.ipynb"
)
OUT_DIR = PROJECT_ROOT / "notebook"
OUT_NB = OUT_DIR / "arc3-duck-gold-v1.ipynb"

# kaggle-cli 1.7.4.5 does not transmit `machine_shape`; a kernel CREATED via
# push gets the account-default accelerator (wrong GPU), while a new VERSION
# of an existing kernel inherits its web-configured accelerator. The v1
# kernel is configured as RTX PRO 6000, so GPU-bearing variants push there.
KERNEL_ID_OVERRIDES = {
    "v6-fullstack": "bingdongni/arc3-duck-gold-v1",
    "v25": "bingdongni/arc3-duck-gold-v1",
}

MY_SOURCE_DATASET = "bingdongni/arc3-gold-baseline-src"
WHEELHOUSE = "driessmit1/arc3-vllm-h100-wheelhouse-v3"
MODEL = "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot"
SOFT_RUNTIME_LIMIT_S = 29_700.0

ASSET_ATTESTATION_CODE = r'''

# Bind the mounted wheelhouse/model layouts to this exact runtime log. Large
# weight shards are represented by path+size; executable wheels and compact
# configuration/index files are content-hashed.
def _arc_asset_sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arc_asset_record(reference: str, root: Path) -> dict:
    import hashlib
    files = sorted(
        (item for item in root.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(root).as_posix(),
    )
    layout = [
        [item.relative_to(root).as_posix(), int(item.stat().st_size)]
        for item in files
    ]
    layout_sha256 = hashlib.sha256(
        json.dumps(layout, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    compact_names = {
        "requirements.lock",
        "config.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
    }
    critical = []
    for item in files:
        relative = item.relative_to(root).as_posix()
        name = item.name.lower()
        should_hash = item.name in compact_names or (
            name.startswith("vllm") and name.endswith(".whl")
        )
        if should_hash:
            critical.append(
                {
                    "path": relative,
                    "size": int(item.stat().st_size),
                    "sha256": _arc_asset_sha256(item),
                }
            )
    return {
        "reference": reference,
        "file_count": len(layout),
        "total_bytes": sum(size for _path, size in layout),
        "layout_sha256": layout_sha256,
        "critical_files": critical,
    }


_arc_external_assets = []
for _arc_reference in DATASET_SOURCES[1:]:
    _arc_root = Path(kaggle_input_paths[_arc_reference])
    if not _arc_root.is_dir():
        raise FileNotFoundError(
            f"Cannot attest missing external dataset {_arc_reference}: {_arc_root}"
        )
    _arc_external_assets.append(_arc_asset_record(_arc_reference, _arc_root))
if not _arc_external_assets:
    raise RuntimeError("No external wheelhouse/model dataset was available for attestation.")
print(
    "ARC_ASSET_ATTESTATION="
    + json.dumps(
        {"schema_version": 1, "assets": _arc_external_assets},
        sort_keys=True,
        separators=(",", ":"),
    ),
    flush=True,
)
'''.strip("\n")


def _replace_exact_once(nb: dict, old: str, new: str, *, label: str) -> None:
    matches = 0
    for cell in nb["cells"]:
        source = "".join(cell.get("source", []))
        count = source.count(old)
        if count:
            source = source.replace(old, new)
            cell["source"] = [source]
            matches += count
    if matches != 1:
        raise AssertionError(f"{label}: expected exactly one template match, found {matches}")


def build(variant: str = "v1", env_overrides: dict = None) -> None:
    out_dir = OUT_DIR.parent / f"notebook-{variant}"
    out_nb = out_dir / f"arc3-duck-gold-{variant}.ipynb"
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))

    # Strip historical execution metadata and assign stable, valid cell IDs.
    nb.setdefault("metadata", {}).pop("papermill", None)
    nb["metadata"]["accelerator"] = "NvidiaRtxPro6000"
    for index, cell in enumerate(nb["cells"]):
        cell["id"] = f"arc-gold-{index:02d}"
        if cell.get("cell_type") == "code":
            cell["execution_count"] = None
            cell["outputs"] = []

    replaced = 0
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if "jeroencottaar/taaf-kaggle-source-share" in src:
            src = src.replace("jeroencottaar/taaf-kaggle-source-share", MY_SOURCE_DATASET)
            if variant in MODEL_DATASETS:
                src = src.replace(
                    '"driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot"',
                    f'"{MODEL_DATASETS[variant]}"',
                )
            if variant in DROP_MODEL_DATASET:
                src = src.replace(', "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot"]', ']')
            cell["source"] = [src]
            replaced += 1
    assert replaced >= 1, "DATASET_SOURCES cell not found"

    # Pin arc-agi and locate the wheel dynamically: the competition source can
    # mount at /kaggle/input/competitions/<slug> or /kaggle/input/<slug> (the
    # hardcoded path failed in the 2026-08-08 v19 run). Exact pin matches the
    # wheelhouse lock and the preflight notebook.arc_agi_pin check.
    _replace_exact_once(
        nb,
        "subprocess.check_call(\n"
        "    [\n"
        "        sys.executable,\n"
        '        "-m",\n'
        '        "pip",\n'
        '        "install",\n'
        '        "--quiet",\n'
        '        "--no-index",\n'
        '        "--no-warn-conflicts",\n'
        '        "--disable-pip-version-check",\n'
        '        "--find-links",\n'
        '        "/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels",\n'
        '        "arc-agi",\n'
        "    ],\n"
        "    stdout=subprocess.DEVNULL,\n"
        ")",
        "def _find_arc_wheel() -> Path:\n"
        '    marker = "arc_agi-0.9.8-py3-none-any.whl"\n'
        '    for root in (Path("/kaggle/input/competitions"), Path("/kaggle/input")):\n'
        "        if not root.exists():\n"
        "            continue\n"
        '        for hit in root.glob("*/*/arc_agi_3_wheels/" + marker):\n'
        "            return hit\n"
        "        for hit in root.rglob(marker):\n"
        "            return hit\n"
        '    raise FileNotFoundError("arc_agi-0.9.8 wheel not found under /kaggle/input")\n'
        "\n"
        "_arc_wheel = _find_arc_wheel()\n"
        "subprocess.check_call(\n"
        "    [\n"
        "        sys.executable,\n"
        '        "-m",\n'
        '        "pip",\n'
        '        "install",\n'
        '        "--quiet",\n'
        '        "--no-index",\n'
        '        "--no-warn-conflicts",\n'
        '        "--disable-pip-version-check",\n'
        '        "--find-links",\n'
        "        str(_arc_wheel.parent),\n"
        '        "arc-agi==0.9.8",\n'
        "    ],\n"
        "    stdout=subprocess.DEVNULL,\n"
        ")",
        label="dynamic wheel locate + pin arc-agi==0.9.8",
    )
    _replace_exact_once(
        nb,
        '    competition_env_files = str(Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels").parent / "environment_files")',
        "    # Locate the offline environment files dynamically (mount differs by run mode).\n"
        "    def _find_environment_files() -> Path:\n"
        '        for root in (Path("/kaggle/input/competitions"), Path("/kaggle/input")):\n'
        "            if not root.exists():\n"
        "                continue\n"
        '            for hit in root.glob("*/*/environment_files"):\n'
        "                if hit.is_dir():\n"
        "                    return hit\n"
        '            for hit in root.rglob("environment_files"):\n'
        "                if hit.is_dir():\n"
        "                    return hit\n"
        '        raise FileNotFoundError("environment_files not found under /kaggle/input")\n'
        "    competition_env_files = str(_find_environment_files())",
        label="dynamic environment_files locate",
    )
    _replace_exact_once(
        nb,
        "NOTEBOOK_START_EPOCH = time.time()",
        "NOTEBOOK_START_EPOCH = time.time()\n"
        "SOFT_RUNTIME_LIMIT_S = 29_700.0\n"
        "SOFT_DEADLINE_EPOCH = NOTEBOOK_START_EPOCH + SOFT_RUNTIME_LIMIT_S",
        label="establish notebook-wide soft deadline",
    )
    _replace_exact_once(
        nb,
        "target.actual_run_as_submission = TRUE_SUBMISSION\n"
        "target.is_competition_rerun = TRUE_SUBMISSION",
        "target.actual_run_as_submission = TRUE_SUBMISSION\n"
        "target.is_competition_rerun = TRUE_SUBMISSION\n"
        "declared_runtime_s = float(getattr(target, \"max_runtime_s\", 0.0) or SOFT_RUNTIME_LIMIT_S)\n"
        "target.max_runtime_s = min(declared_runtime_s, SOFT_RUNTIME_LIMIT_S)",
        label="clamp deployment target runtime",
    )
    _replace_exact_once(
        nb,
        "# Outside a real submission, stop ~10 min before the wall-clock budget for a graceful exit.\n"
        "soft_end = None\n"
        "if not TRUE_SUBMISSION:\n"
        "    budget = float(getattr(target, \"max_runtime_s\", 0.0) or 0.0)\n"
        "    if budget > 0:\n"
        "        soft_end = datetime.fromtimestamp(NOTEBOOK_START_EPOCH) + timedelta(seconds=budget - min(600.0, budget / 2))",
        "# Reserve 45 minutes for teardown, parquet finalization, and Kaggle output collection.\n"
        "# The same deadline applies to real submissions and offline rehearsals.\n"
        "soft_end = datetime.fromtimestamp(SOFT_DEADLINE_EPOCH)\n"
        "remaining_runtime_s = SOFT_DEADLINE_EPOCH - time.time()\n"
        "if remaining_runtime_s <= 0:\n"
        "    raise TimeoutError(\"Notebook setup exhausted the 8h15m execution budget.\")\n"
        "print(f\"taaf.kaggle: solver soft deadline in {remaining_runtime_s:.1f}s\", flush=True)",
        label="apply soft deadline to every run mode",
    )

    # retitle first markdown cell
    first = nb["cells"][0]
    if first["cell_type"] == "markdown":
        text = "".join(first["source"])
        text = text.replace(
            "# Tufa Labs ARC3 submission",
            f"# ARC-GOLD Duck++ {variant} (Tufa Duck harness + efficiency/loop/goal patches)",
        )
        first["source"] = [text]

    # env overrides must land in cell 2 (first code cell), before any framework import.
    if env_overrides:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                inject = "\n".join(
                    f'os.environ["{k}"] = {v!r}  # ARC-GOLD variant {variant}'
                    for k, v in env_overrides.items()
                )
                src = src.replace(
                    'os.environ["ONLY_RESET_LEVELS"] = "true"',
                    'os.environ["ONLY_RESET_LEVELS"] = "true"\n' + inject,
                )
                cell["source"] = [src]
                break

    _replace_exact_once(
        nb,
        "# Make one-off changes to `bm`, `bm.games`, or `bm.solver` here before the run starts.\n"
        "# Example:\n"
        "# bm.label = f\"{bm.label}-debug\"",
        "# Competition Mode permits one make() per environment. Keep one pass for\n"
        "# submission; offline rehearsal may override this in a separate local runner.\n"
        "bm.n_passes = 1",
        label="enforce Competition Mode one-pass rule",
    )
    _replace_exact_once(
        nb,
        "BUNDLE_DIR = _find_bundle_dir()\n"
        'print(f"taaf.kaggle: source bundle = {BUNDLE_DIR}")',
        "BUNDLE_DIR = _find_bundle_dir()\n"
        "# Datasets pushed with `--dir-mode zip` carry the source tree as src.zip\n"
        "# (kaggle-cli's top-level-only walker cannot upload nested trees, and a\n"
        "# 1000-file sequential upload outlives blob-token TTL). Materialize a real\n"
        "# bundle layout in the writable working directory for downstream cells.\n"
        "_src_zip = BUNDLE_DIR / \"src.zip\"\n"
        "if _src_zip.is_file():\n"
        "    import shutil\n"
        "    import zipfile\n"
        "    _bundle = WORKING_DIR / \"src-bundle\"\n"
        "    _bundle.mkdir(parents=True, exist_ok=True)\n"
        "    with zipfile.ZipFile(_src_zip) as _zf:\n"
        "        _zf.extractall(_bundle)\n"
        "    for _entry in BUNDLE_DIR.iterdir():\n"
        "        if _entry.is_file() and _entry.name != \"src.zip\":\n"
        "            shutil.copy2(_entry, _bundle / _entry.name)\n"
        "    BUNDLE_DIR = _bundle\n"
        'print(f"taaf.kaggle: source bundle = {BUNDLE_DIR}")',
        label="src.zip materialization for dir-mode zip datasets",
    )
    _replace_exact_once(
        nb,
        'print(f"taaf.kaggle: input paths = {setup_env[\'TAAF_KAGGLE_INPUT_PATHS\']}")',
        'print(f"taaf.kaggle: input paths = {setup_env[\'TAAF_KAGGLE_INPUT_PATHS\']}")\n'
        + ASSET_ATTESTATION_CODE,
        label="inject external asset attestation",
    )

    out_nb.write_text(json.dumps(nb), encoding="utf-8")
    size = out_nb.stat().st_size
    print(f"wrote {out_nb} ({size} bytes)")

    # Build dataset_sources: always include our source bundle, conditionally include wheelhouse and model dataset
    ds = [MY_SOURCE_DATASET]
    if variant not in DROP_WHEELHOUSE:
        ds.append(WHEELHOUSE)
    elif variant in VLLM_WHEEL_DATASETS:
        ds.append(VLLM_WHEEL_DATASETS[variant])
    if variant not in DROP_MODEL_DATASET and variant not in MODEL_SOURCES:
        ds.append(MODEL_DATASETS.get(variant, MODEL))
    kernel_id = KERNEL_ID_OVERRIDES.get(variant, f"bingdongni/arc3-duck-gold-{variant}")
    kernel_title = kernel_id.split("/", 1)[1]
    metadata = {
        "id": kernel_id,
        "title": kernel_title,
        "code_file": out_nb.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": ds,
        "model_sources": MODEL_SOURCES.get(variant, []),
        "competition_sources": ["arc-prize-2026-arc-agi-3"],
        "kernel_sources": KERNEL_SOURCES.get(variant, []),
        "machine_shape": MACHINE_SHAPES.get(variant, "NvidiaRtxPro6000"),
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'kernel-metadata.json'}")


VARIANTS = {
    "v1": {},
    "v18-scientist-shadow": {
        # Frozen Duck actions plus auditable Scientist traces.
        "ARC_SCIENTIST_MODE": "shadow",
        "ARC_SCIENTIST_SINGLE_ACTION": "0",
        "ARC_SCIENTIST_CROSS_GAME_PRIORS": "0",
        "ARC_GOLD_MODEL_LIBRARY": "0",
        "ARC_GOLD_CGIT_ENABLE": "0",
        "ARC_GOLD_SCHEMA_TOOLS": "0",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_STABLE_STEP_SEED": "1",
        "LOCAL_ANALYZER_SEED": "0",
        "LOCAL_ANALYZER_TEMPERATURE": "0",
        "LOCAL_ANALYZER_TOP_P": "1",
    },
    "v19-scientist-assist": {
        # Event-triggered typed evidence and one action per verification step.
        "ARC_SCIENTIST_MODE": "assist",
        "ARC_SCIENTIST_SINGLE_ACTION": "1",
        "ARC_SCIENTIST_MAX_CONTEXT_TOKENS": "120",
        "ARC_SCIENTIST_REPLAN_AFTER": "6",
        "ARC_SCIENTIST_FALLBACK_AFTER": "12",
        "ARC_SCIENTIST_CROSS_GAME_PRIORS": "0",
        "ARC_GOLD_MODEL_LIBRARY": "0",
        "ARC_GOLD_CGIT_ENABLE": "0",
        "ARC_GOLD_SCHEMA_TOOLS": "0",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_STABLE_STEP_SEED": "1",
        "LOCAL_ANALYZER_SEED": "0",
        "LOCAL_ANALYZER_TEMPERATURE": "0",
        "LOCAL_ANALYZER_TOP_P": "1",
    },
    "v20-scientist-control": {
        # Research-only until the offline promotion gates pass.
        "ARC_SCIENTIST_MODE": "control",
        "ARC_SCIENTIST_SINGLE_ACTION": "0",
        "ARC_SCIENTIST_ALLOW_ACTIVE_PROBES": "0",
        "ARC_SCIENTIST_CROSS_GAME_PRIORS": "0",
        "ARC_GOLD_MODEL_LIBRARY": "0",
        "ARC_GOLD_CGIT_ENABLE": "0",
        "ARC_GOLD_SCHEMA_TOOLS": "0",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_STABLE_STEP_SEED": "1",
        "LOCAL_ANALYZER_SEED": "0",
        "LOCAL_ANALYZER_TEMPERATURE": "0",
        "LOCAL_ANALYZER_TOP_P": "1",
    },
    "v6-fullstack": {
        # v6 minimal host-driven stack. Every enabled mechanism is conditional,
        # game-agnostic, and has zero fixed prompt cost except the existing
        # certified model-library tool contract. Do NOT re-enable D2-D14 en masse.
        "ARC_GOLD_E_GUARDS": "1",
        "ARC_GOLD_E_TURN_TOKEN_BUDGET": "8000",
        "ARC_GOLD_E_MAX_TOOL_ROUNDS": "8",
        # ngram speculative decode FAILED live validation (2026-08-15 v23:
        # vLLM engine 500-storm at t=580s under concurrent load, then died;
        # the same stack without it ran 2h21m on 08-08). Off until a dedicated
        # smoke test passes; throughput is handled by the E-plane turn caps.
        "ARC_GOLD_NGRAM_SPEC": "0",
        "ARC_GOLD_P_LAYER": "1",
        # OFF: grid-keyed no-op suppression was violated on 8/25 real games
        # (hidden timers/animation phases break grid identity). Revisit only
        # with a step-conditioned key + a green validate_v6 rerun.
        "ARC_GOLD_O_CONFIRMED_NOOP_GUARD": "0",
        "ARC_GOLD_M_FRAME_ARCHIVE": "1",
        "ARC_GOLD_MODEL_LIBRARY": "1",
        "ARC_GOLD_V_RETRODICT_GATE": "1",
        "ARC_GOLD_EXPECT_CHECK": "1",
        # Preserve pure Duck policy/prompt overlays: all historical behavior
        # modifiers remain off. The model retains final action authority.
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_CGIT_ENABLE": "0",
    },
    "v25": {
        # v6 mechanisms + the full serving-discipline fix set validated by the
        # 08-15/16 failure forensics and cross-checked against the public
        # Gemma recipes (400s request timeout, 20 seqs) and v20 (8192 cap).
        "ARC_GOLD_E_GUARDS": "1",
        "ARC_GOLD_E_TURN_TOKEN_BUDGET": "8000",
        "ARC_GOLD_E_MAX_TOOL_ROUNDS": "8",
        "ARC_GOLD_NGRAM_SPEC": "0",
        "ARC_GOLD_P_LAYER": "1",
        "ARC_GOLD_O_CONFIRMED_NOOP_GUARD": "0",
        "ARC_GOLD_M_FRAME_ARCHIVE": "1",
        "ARC_GOLD_MODEL_LIBRARY": "1",
        "ARC_GOLD_V_RETRODICT_GATE": "1",
        "ARC_GOLD_EXPECT_CHECK": "1",
        # Serving discipline (v24 root cause + proven-recipe cross-validation):
        # bounded generation, 400s read timeout, 20 concurrent sequences.
        "LOCAL_ANALYZER_MAX_OUTPUT": "8192",
        "LOCAL_ANALYZER_TIMEOUT": "400",
        "ARC_GOLD_MAX_NUM_SEQS": "20",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_CGIT_ENABLE": "0",
    },
    "v2-diff": {"ARC_GOLD_DIFF_IMAGE": "1"},
    "v3-lowtemp": {"LOCAL_ANALYZER_TEMPERATURE": "0.3"},
    "v4-l4": {"KAGGLE_GPU_TYPE": "l4", "KAGGLE_GPU_COUNT": "4", "ARC_GOLD_TP_SIZE": "4"},
    "v5-35b": {
        "ARC_GOLD_MODEL_OWNER": "cmechevalier",
        "ARC_GOLD_MODEL_SLUG": "face-of-agi-qwen36-35b-fp8-weights",
        "ARC_GOLD_SERVED_MODEL_NAME": "cmechevalier/Qwen3.6-35B-FP8",
        "ARC_GOLD_ABANDON_ENABLED": "0",
    },
    "v6-noabandon": {"ARC_GOLD_ABANDON_ENABLED": "0"},
    "v14-schema-cgit": {
        # Final: 27B stock + schema tools (S8) + CGIT, prescriptive features OFF
        "ARC_GOLD_SCHEMA_TOOLS": "1",
        "ARC_GOLD_VERIFY_MODEL": "1",
        "ARC_GOLD_EXPECT_CHECK": "1",
        "ARC_GOLD_CGIT_ENABLE": "1",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
    },
    "v15-lowtemp": {
        "LOCAL_ANALYZER_TEMPERATURE": "0.3",
        "ARC_GOLD_SCHEMA_TOOLS": "1",
        "ARC_GOLD_VERIFY_MODEL": "1",
        "ARC_GOLD_EXPECT_CHECK": "1",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_CGIT_ENABLE": "0",
    },
    "v12-l3": {
        # D2: stock Duck + progress-linked dynamic time budget (model-invisible)
        "ARC_GOLD_L3_ENABLED": "1",
        "ARC_GOLD_L3_BASE_MINUTES": "60",
        "ARC_GOLD_L3_EXTEND_MINUTES": "45",
        "ARC_GOLD_L3_MAX_MINUTES": "210",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_VERIFY_MODEL": "0",
        "ARC_GOLD_SCHEMA_TOOLS": "0",
    },
    "v11-gptoss": {
        "ARC_GOLD_MODEL_PROFILE": "gptoss",
        "ARC_GOLD_CONTEXT_WINDOW": "24576",
        "ARC_GOLD_MAX_MODEL_LEN": "40960",
        "ARC_GOLD_MAX_NUM_SEQS": "24",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_VERIFY_MODEL": "0",
        "ARC_GOLD_SCHEMA_TOOLS": "0",
    },
    "v10-schema": {
        # S8 Schema-Lite: stock Duck behavior + certified world-model tools + ECP
        "ARC_GOLD_SCHEMA_TOOLS": "1",
        "ARC_GOLD_VERIFY_MODEL": "1",
        "ARC_GOLD_EXPECT_CHECK": "1",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
    },
    "v9-rich": {
        "ARC_GOLD_MULTIMODAL_UPSCALE": "8",
        "ARC_GOLD_CONTEXT_WINDOW": "49152",
        # stock Duck prompt/features: all gold behavior flags OFF
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_VERIFY_MODEL": "0",
    },
    "v8-35b-plain": {
        "ARC_GOLD_MODEL_OWNER": "cmechevalier",
        "ARC_GOLD_MODEL_SLUG": "face-of-agi-qwen36-35b-fp8-weights",
        "ARC_GOLD_SERVED_MODEL_NAME": "cmechevalier/Qwen3.6-35B-FP8",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_VERIFY_MODEL": "0",
    },
    "v7-plain": {
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
        "ARC_GOLD_VERIFY_MODEL": "0",
    },
    "v13-gemma": {
        # Gemma-4-31B-it + S8 Schema-Lite + ECP (Reki 2nd-place model)
        "ARC_GOLD_MODEL_PROFILE": "gemma",
        "ARC_GOLD_SCHEMA_TOOLS": "1",
        "ARC_GOLD_VERIFY_MODEL": "1",
        "ARC_GOLD_EXPECT_CHECK": "1",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
    },
    "v14-schema-cgit": {
        # S8 Schema-Lite + CGIT (cross-game insight transfer) + 27B
        "ARC_GOLD_SCHEMA_TOOLS": "1",
        "ARC_GOLD_VERIFY_MODEL": "1",
        "ARC_GOLD_EXPECT_CHECK": "1",
        "ARC_GOLD_CGIT_ENABLE": "1",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
    },
    "v14-gemma-cgit": {
        # Gemma-4-31B-it + S8 Schema-Lite + CGIT + ECP
        "ARC_GOLD_MODEL_PROFILE": "gemma",
        "ARC_GOLD_SCHEMA_TOOLS": "1",
        "ARC_GOLD_VERIFY_MODEL": "1",
        "ARC_GOLD_EXPECT_CHECK": "1",
        "ARC_GOLD_CGIT_ENABLE": "1",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
    },
    "ite-drvs": {
        # ITE-DRVS host + Gemma-4-31B program proposer. LLM never picks Action.
        "ARC_GOLD_ITE_DRVS": "1",
        "ARC_GOLD_MODEL_PROFILE": "gemma",
        "ARC_GOLD_SERVED_MODEL_NAME": "google/gemma-4-31b-it",
        "ITE_LLM_MODEL": "google/gemma-4-31b-it",
        "ITE_LLM_TIMEOUT": "400",
        "ARC_GOLD_MAX_MODEL_LEN": "16384",
        "VLLM_MAX_NUM_SEQS": "20",
        "FLASHINFER_SAMPLER": "0",
        "KAGGLE_GPU_TYPE": "rtx-pro-6000",
        "KAGGLE_GPU_COUNT": "1",
        "LOCAL_ANALYZER_MAX_OUTPUT": "8192",
        "ARC_GOLD_SCHEMA_TOOLS": "0",
        "ARC_GOLD_VERIFY_MODEL": "0",
        "ARC_GOLD_EXPECT_CHECK": "0",
        "ARC_GOLD_CGIT_ENABLE": "0",
        "ARC_GOLD_MODEL_LIBRARY": "0",
        "ARC_GOLD_P_LAYER": "0",
        "ARC_GOLD_NGRAM_SPEC": "0",
        "ARC_GOLD_SCORE_AWARENESS": "0",
        "ARC_GOLD_EFFICIENCY_FEEDBACK": "0",
        "ARC_GOLD_STUCK_WARNING": "0",
        "ARC_GOLD_ABANDON_ENABLED": "0",
        "ARC_GOLD_GOAL_DISCOVERY": "0",
        "ARC_GOLD_PRESERVE_ON_GAME_OVER": "0",
        "ARC_GOLD_STALE_WM_WARNING": "0",
        "ARC_GOLD_DIFF_IMAGE": "0",
    },
}

MACHINE_SHAPES = {"v4-l4": "NvidiaL4x4"}
MODEL_DATASETS = {
    "v5-35b": "cmechevalier/face-of-agi-qwen36-35b-fp8-weights",
    "v8-35b-plain": "cmechevalier/face-of-agi-qwen36-35b-fp8-weights",
}
# variants that attach a Kaggle Models hub model instead of the model dataset
MODEL_SOURCES = {
    "v11-gptoss": ["danielhanchen/gpt-oss-120b/Transformers/default/1"],
    "v13-gemma": ["google/gemma-4/Transformers/gemma-4-31b-it/1"],
    "v14-gemma-cgit": ["google/gemma-4/Transformers/gemma-4-31b-it/1"],
    "ite-drvs": ["google/gemma-4/Transformers/gemma-4-31b-it/1"],
}
# variants whose notebook DATASET_SOURCES should drop the model dataset
DROP_MODEL_DATASET = {"v11-gptoss", "v13-gemma", "v14-gemma-cgit", "ite-drvs"}
# variants that use kernel sources (e.g. vllm-deps) instead of wheelhouse dataset
KERNEL_SOURCES = {
    "v11-gptoss": ["philipvonderlind/vllm-deps"],
    "ite-drvs": ["philipvonderlind/vllm-deps"],
}
# variants whose DATASET_SOURCES should drop the wheelhouse (they use kernel sources or a different vLLM wheel dataset instead)
DROP_WHEELHOUSE = {"v11-gptoss", "v13-gemma", "v14-gemma-cgit", "ite-drvs"}
# variants that use a different vLLM wheel dataset instead of the default wheelhouse
VLLM_WHEEL_DATASETS = {
    "v13-gemma": "ko0kip/vllm-0230-offline",
    "v14-gemma-cgit": "ko0kip/vllm-0230-offline",
    "ite-drvs": "ruichardliu/vllm-0230-offline",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variants",
        nargs="*",
        help="Exact variant names; default builds every declared variant.",
    )
    args = parser.parse_args()
    requested = args.variants or list(VARIANTS)
    unknown = sorted(set(requested) - set(VARIANTS))
    if unknown:
        parser.error(f"unknown variants: {unknown}")
    for variant in requested:
        overrides = VARIANTS[variant]
        build(variant, overrides)


if __name__ == "__main__":
    main()

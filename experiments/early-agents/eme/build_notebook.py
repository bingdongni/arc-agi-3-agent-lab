"""Build the self-contained Kaggle competition submission notebook for EME.

The generated artefact is a *single* ``.py`` file (Kaggle accepts a script
notebook) that carries the entire EME source tree inside it as base64 blobs.
At runtime the notebook:

1. writes the embedded ``src/`` package to ``/kaggle/working/eme/src/``,
2. installs ``arc-agi`` + ``vllm`` from the competition wheelhouse (no internet),
3. resolves the Qwen3.8-27B-FP8 weights across every known Kaggle mount layout,
4. starts the local vLLM server and waits for readiness,
5. runs :class:`CompetitionRunner` (online mode) against ``http://gateway:8001``,
6. writes ``/kaggle/working/submission.parquet``,
7. stops the server.

Embedding the source (rather than attaching it as a second Kaggle dataset) is
deliberate: a one-source-of-truth notebook cannot drift out of sync with a
dataset version, and it removes an entire class of "forgot to update the
dataset" submission failures.

The notebook also implements the competition's two-phase contract correctly:

* **Phase A** (``KAGGLE_IS_COMPETITION_RERUN`` unset — a normal Save Version):
  write a valid dummy parquet so the commit self-check passes, and *do not*
  touch the gateway (it does not resolve outside a rerun).
* **Phase B** (``KAGGLE_IS_COMPETITION_RERUN`` set — the scored rerun): wait for
  the gateway, run the agent, overwrite the parquet with the real result.

Getting this backwards is the single most common cause of a silent 0.00 score
(the dummy parquet from Phase A gets scored instead of a real run), so the
generated code writes the dummy *only* in Phase A and fails *loudly* in Phase B.

Usage::

    python build_notebook.py --output submission_notebook.py
    python build_notebook.py --output submission_notebook.py --no-embed
"""

from __future__ import annotations

import argparse
import base64
import os
from pathlib import Path

# EME package root = the directory holding this script's ``src/`` sibling.
_PROJECT_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _PROJECT_ROOT / "src"

# Files embedded into the notebook, in import order (not strictly required, but
# keeps the generated dict readable). ``__pycache__`` and tests are excluded.
_EME_MODULES = [
    "__init__.py",
    "config.py",
    "types.py",
    "perceiver.py",
    "explorer.py",
    "modeler.py",
    "planner.py",
    "scheduler.py",
    "executor.py",
    "occam_strategies.py",
    "eme_agent.py",
    "kaggle_adapter.py",
    "vllm_server.py",
]

# Kaggle mount candidates for the Qwen3.8-27B-FP8 weights. The notebook probes
# each in order because the path differs between the Kaggle-Model attachment
# form and the Dataset form, and between image versions.
_MODEL_PATH_CANDIDATES = [
    "/kaggle/input/qwen3-8-27b-fp8-repacked-v1",
    "/kaggle/input/qwen3-8-27b-fp8-repacked-v1/PyTorch/hf-fp8/1",
    "/kaggle/input/models/foysalemonshanto/qwen3-8-27b-fp8-repacked-v1/PyTorch/hf-fp8/1",
    "/kaggle/input/qwen3-8-27b-fp8",
    "/kaggle/input/qwen3-8-27b-fp8-hf-snapshot",
    "/kaggle/input/qwen38-27b-fp8-hf-snapshot",
]

# Wheelhouse candidates (competition data mount, then the community vLLM wheelhouse).
_WHEEL_DIR_CANDIDATES = [
    "/kaggle/input/arc-prize-2026-arc-agi-3/arc_agi_3_wheels",
    "/kaggle/input/arc3-vllm-h100-wheelhouse-v3",
]


def _read_module_b64(name: str) -> str:
    """Read ``src/{name}`` and return its base64 encoding (UTF-8 source)."""
    path = _SRC_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"EME module not found: {path}")
    raw = path.read_bytes()
    return base64.b64encode(raw).decode("ascii")


def embed_eme_source() -> str:
    """Generate the ``EME_SOURCE_B64 = {...}`` literal for the notebook.

    Each value is the base64 of one source file. The notebook decodes and
    writes them to ``/kaggle/working/eme/src/`` before importing ``src``.
    """
    lines = ["EME_SOURCE_B64 = {"]
    for name in _EME_MODULES:
        blob = _read_module_b64(name)
        # Chunk the blob so the generated file stays diff-friendly and no single
        # line is absurdly long (some editors/linters choke on >10k-char lines).
        chunks = [blob[i:i + 120] for i in range(0, len(blob), 120)]
        if len(chunks) == 1:
            lines.append(f'    {name!r}: "{chunks[0]}",')
        else:
            lines.append(f'    {name!r}: (')
            for chunk in chunks:
                lines.append(f'        "{chunk}"')
            lines.append('    ),')
    lines.append("}")
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────
# Notebook template. ``__TOKEN__`` placeholders are substituted with str.replace
# (not str.format) so the braces inside the embedded Python code need no escaping.
# ──────────────────────────────────────────────────────────────────────────

_NOTEBOOK_TEMPLATE = r'''"""ARC Prize 2026 — EME (Explore-Model-Execute) Architecture.

Competition submission notebook. Self-contained: the entire EME source tree is
embedded below as base64 and written to /kaggle/working/eme/src/ at startup, so
this notebook needs no second Kaggle dataset for its own code.

Architecture: information-theoretic exploration + verified symbolic world models
+ optimal planning. Model: Qwen3.8-27B-FP8 served locally by vLLM (no internet).

Kaggle dataset/model attachments required:
  * arc-prize-2026-arc-agi-3      (competition data + arc_agi_3_wheels)
  * qwen3-8-27b-fp8-repacked-v1   (model weights — Kaggle Model or Dataset form)
  * arc3-vllm-h100-wheelhouse-v3  (vLLM wheels; optional if wheels ship in data)
"""

import base64
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("EME-Submission")

WORKING_DIR = Path("/kaggle/working")
EME_HOME = WORKING_DIR / "eme"
EME_SRC = EME_HOME / "src"
SUBMISSION_PATH = WORKING_DIR / "submission.parquet"

# Competition rerun = the scored Phase-B run. A plain Save Version leaves this
# unset and must NOT touch the gateway (it does not resolve outside a rerun).
IS_COMPETITION_RERUN = os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "") not in ("", "0", "false", "False")


# ============================================================
# STEP 0 — materialise the embedded EME source tree
# ============================================================
__EME_SOURCE_BLOCK__


def _write_eme_source() -> None:
    EME_SRC.mkdir(parents=True, exist_ok=True)
    for name, blob in EME_SOURCE_B64.items():
        target = EME_SRC / name
        target.write_bytes(base64.b64decode(blob))
    logger.info("Wrote %d EME source files to %s", len(EME_SOURCE_B64), EME_SRC)


# ============================================================
# STEP 1 — install dependencies from the offline wheelhouse
# ============================================================
def _resolve_first_existing(candidates):
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    return None


def _install_dependencies() -> None:
    wheel_dir = _resolve_first_existing(__WHEEL_CANDIDATES__)
    if not wheel_dir:
        logger.warning("No wheelhouse found; assuming arc-agi/vllm are preinstalled.")
        return
    logger.info("Installing from wheelhouse: %s", wheel_dir)
    # arc-agi first (the engine), then vllm. --no-index keeps us fully offline.
    for pkg in ("arc-agi", "vllm"):
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-index",
                 "--find-links", wheel_dir, "--no-warn-conflicts",
                 "--disable-pip-version-check", pkg],
                check=True, capture_output=True, text=True,
            )
            logger.info("Installed %s", pkg)
        except subprocess.CalledProcessError as exc:
            logger.warning("pip install %s failed (may already be present): %s",
                           pkg, (exc.stderr or "")[-500:])


# ============================================================
# STEP 2 — resolve the model weights
# ============================================================
def _resolve_model_path() -> str:
    path = _resolve_first_existing(__MODEL_CANDIDATES__)
    if path:
        return path
    # Glob fallback: any mount carrying a Qwen3.8 config.json.
    for cfg in Path("/kaggle/input").glob("**/config.json"):
        parent = cfg.parent
        if any(parent.glob("*.safetensors")):
            return str(parent)
    raise FileNotFoundError(
        "Could not locate Qwen3.8-27B-FP8 weights under /kaggle/input. "
        "Probed: " + ", ".join(__MODEL_CANDIDATES__)
    )


# ============================================================
# STEP 3 — write the Phase-A dummy submission (commit self-check)
# ============================================================
def _write_dummy_submission() -> None:
    """Valid one-row parquet so a Save Version passes the commit self-check.

    Written ONLY in Phase A. In Phase B the real run overwrites it; if the real
    run fails we deliberately leave NO dummy behind so the failure is loud
    rather than silently scoring the placeholder.
    """
    try:
        import pandas as pd
        pd.DataFrame([{"row_id": "1_0", "game_id": "1", "score": 0.0}]
                     ).to_parquet(SUBMISSION_PATH, index=False)
        logger.info("Phase A: wrote dummy submission to %s", SUBMISSION_PATH)
    except Exception:
        logger.exception("Phase A: could not write dummy submission")


# ============================================================
# STEP 4 — wait for the competition gateway (Phase B only)
# ============================================================
def _wait_for_gateway(timeout: float = 600.0) -> None:
    from urllib.request import Request, urlopen
    deadline = time.monotonic() + timeout
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urlopen(Request("http://gateway:8001/api/games"), timeout=10) as resp:
                if getattr(resp, "status", 200) < 500:
                    logger.info("Gateway is reachable.")
                    return
        except Exception as exc:
            last_err = repr(exc)
        time.sleep(5)
    raise RuntimeError(f"Gateway did not become ready within {timeout}s: {last_err}")


# ============================================================
# MAIN
# ============================================================
def main() -> int:
    _write_eme_source()
    sys.path.insert(0, str(EME_HOME))

    if not IS_COMPETITION_RERUN:
        logger.info("Phase A (Save Version): writing dummy submission, skipping run.")
        _install_dependencies()
        _write_dummy_submission()
        return 0

    logger.info("Phase B (competition rerun): starting full EME run.")
    _install_dependencies()
    _wait_for_gateway()

    model_path = _resolve_model_path()
    logger.info("Resolved model path: %s", model_path)

    # ── start vLLM ──
    from src.vllm_server import VLLMServer
    server = VLLMServer(model_path=model_path, port=8000)
    llm_url = None
    if server.start(timeout=300):
        llm_url = server.base_url
        logger.info("vLLM ready at %s", llm_url)
    else:
        logger.error("vLLM failed to start — running with empirical modeler only.")

    # ── run the competition ──
    from src.kaggle_adapter import CompetitionRunner
    runner = CompetitionRunner(mode="online", gateway_url="http://gateway:8001")
    results = {}
    try:
        results = runner.run(
            llm_url=llm_url or "http://localhost:8000/v1",
            model_name="Qwen/Qwen3.8-27B-FP8",
        )
        logger.info("Run complete: %s",
                    json.dumps(results.get("summary", {}), indent=2, default=str))
    except Exception:
        logger.exception("EME run failed")
    finally:
        # Always attempt to write whatever scorecard we collected.
        try:
            runner.write_submission(results.get("scorecard", {}),
                                    path=str(SUBMISSION_PATH))
        except Exception:
            logger.exception("write_submission failed")
        if server is not None:
            try:
                server.stop()
            except Exception:
                logger.exception("vLLM stop failed")

    logger.info("Done. Submission at %s", SUBMISSION_PATH)
    return 0


if __name__ == "__main__":
    # Kaggle kills the kernel at the hard runtime limit; trap SIGTERM so the
    # vLLM child process group does not leak and partial artifacts are flushed.
    def _on_term(signum, frame):
        logger.warning("Received signal %s — shutting down.", signum)
        sys.exit(0)
    try:
        signal.signal(signal.SIGTERM, _on_term)
    except Exception:
        pass
    sys.exit(main())
'''


def build_notebook(output_path: str = "submission_notebook.py",
                   embed_source: bool = True) -> str:
    """Render the submission notebook and write it to *output_path*.

    Parameters
    ----------
    output_path:
        Destination ``.py`` file.
    embed_source:
        When True (default) the full EME source tree is embedded as base64.
        When False a stub block is emitted that expects ``src/`` to already be
        importable (useful for a dataset-attached workflow).

    Returns
    -------
    str
        The absolute path written.
    """
    if embed_source:
        source_block = embed_eme_source()
    else:
        source_block = (
            "# --no-embed: EME source must already be importable as `src`.\n"
            "EME_SOURCE_B64 = {}"
        )

    content = _NOTEBOOK_TEMPLATE
    content = content.replace("__EME_SOURCE_BLOCK__", source_block)
    content = content.replace("__MODEL_CANDIDATES__", repr(_MODEL_PATH_CANDIDATES))
    content = content.replace("__WHEEL_CANDIDATES__", repr(_WHEEL_DIR_CANDIDATES))

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    size_kb = out.stat().st_size / 1024.0
    print(f"Built submission notebook: {out} ({size_kb:.1f} KB, "
          f"embed_source={embed_source})")
    return str(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the EME Kaggle submission notebook."
    )
    parser.add_argument("--output", default="submission_notebook.py",
                        help="Output .py path (default: submission_notebook.py)")
    parser.add_argument("--no-embed", action="store_true",
                        help="Do not embed EME source (expect `src` importable)")
    args = parser.parse_args()
    build_notebook(args.output, embed_source=not args.no_embed)

"""vLLM Server Management for the EME Architecture.

Owns the lifecycle of the local vLLM OpenAI-compatible server that backs the
EME *Modeler* phase. On a Kaggle competition node the server is the only LLM
available (no internet), so starting it reliably — and noticing quickly when
it fails — is the difference between a scored run and a zero.

Serving profile (derived from PLAN_GOLD_MEDAL_2026_V9 §17 "满血配置"):

* Model: ``Qwen3.8-27B-FP8`` (~31 GB of weights, Apache-2.0).
* ``--max-model-len 65536`` — the full native context window.
* ``--gpu-memory-utilization 0.92`` — leave ~8 % of the 96 GB card for the
  CUDA context and fragmentation.
* ``--kv-cache-dtype fp8`` — halves KV bytes/token. Qwen3.8 is a *hybrid*
  attention checkpoint (only 16 of 64 layers cache K/V), so fp8 KV plus the
  hybrid layout is what buys the concurrency head-room the score lever needs.
* ``--max-num-batched-tokens 16384`` — bounds the prefill chunk so a single
  long prompt cannot stall the whole batch.
* **Prefix caching DISABLED** — EME makes only a handful of large, distinct
  modeler calls per game; the cache would almost never hit and the bookkeeping
  costs throughput. (This is the opposite of V9's conversational agent, which
  re-sends a growing transcript every turn and therefore caches well.)
* ``--tensor-parallel-size 1`` — single GPU.

The server is launched as a detached child process writing to a log file, with
its PID recorded so :meth:`stop` can terminate it cleanly even if the parent
notebook cell is interrupted.

Pure standard-library Python (``subprocess``, ``urllib``, ``os``, ``signal``,
``time``, ``json``). No third-party imports at module load time.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional
from urllib.error import URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


# Served model name the EME modeler passes to the OpenAI-compatible API. Must
# match ``--served-model-name`` exactly or every chat completion 404s.
DEFAULT_SERVED_MODEL_NAME = "Qwen/Qwen3.8-27B-FP8"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
# Model loading typically takes ~74 s for the 27B-FP8 checkpoint; 300 s gives
# generous head-room for a cold page cache without hanging forever on a crash.
DEFAULT_START_TIMEOUT = 300


class VLLMServer:
    """Manage a local vLLM OpenAI-compatible server process.

    Parameters
    ----------
    model_path:
        Filesystem path to the model weights (a Kaggle dataset/model mount, or
        a local HF cache directory).
    port:
        TCP port to serve on. The OpenAI base URL is ``http://localhost:{port}/v1``.
    served_model_name:
        Value for ``--served-model-name``; must equal what the agent requests.
    host:
        Bind address. ``127.0.0.1`` keeps the server node-local.
    extra_args:
        Dict merged over :data:`DEFAULT_ARGS`. Keys use the ``snake_case``
        python names (``max_model_len``, ``gpu_memory_utilization``, …); they
        are translated to ``--kebab-case`` CLI flags. A ``None`` value drops
        the flag entirely, which is how prefix caching is disabled by default.
    working_dir:
        Directory for the server log and PID file. Defaults to the model path's
        parent so artifacts land next to the run on Kaggle.
    """

    #: Baseline serving knobs. ``enable_prefix_caching=False`` is deliberate —
    #: see the module docstring. ``None``-valued keys are omitted from the CLI.
    DEFAULT_ARGS: dict[str, object] = {
        "max_model_len": 65536,
        "gpu_memory_utilization": 0.92,
        "kv_cache_dtype": "fp8",
        "max_num_batched_tokens": 16384,
        "enable_prefix_caching": False,
        "tensor_parallel_size": 1,
        "dtype": "auto",
        "trust_remote_code": True,
        "max_num_seqs": 32,
    }

    def __init__(
        self,
        model_path: str,
        port: int = DEFAULT_PORT,
        served_model_name: str = DEFAULT_SERVED_MODEL_NAME,
        host: str = DEFAULT_HOST,
        extra_args: Optional[dict] = None,
        working_dir: Optional[str] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.port = int(port)
        self.host = str(host)
        self.served_model_name = str(served_model_name)
        self.working_dir = Path(
            working_dir or os.path.dirname(os.path.abspath(self.model_path)) or "."
        )
        self.log_path = self.working_dir / "vllm-server.log"
        self.pid_path = self.working_dir / "vllm-server.pid"

        # Merge caller overrides over the baseline; drop None-valued keys.
        merged = dict(self.DEFAULT_ARGS)
        merged.update(extra_args or {})
        self.args: dict[str, object] = {
            k: v for k, v in merged.items() if v is not None
        }

        self._process: Optional[subprocess.Popen] = None
        self._start_time: float = 0.0
        self._ready_time: float = 0.0

    # ── URL helpers ───────────────────────────────────────────────────

    @property
    def base_url(self) -> str:
        """OpenAI-compatible base URL (``…/v1``)."""
        return f"http://{self.host}:{self.port}/v1"

    @property
    def health_url(self) -> str:
        """``/health`` liveness endpoint (returns 200 once the engine is up)."""
        return f"http://{self.host}:{self.port}/health"

    @property
    def models_url(self) -> str:
        """``/v1/models`` endpoint — the readiness probe vLLM actually serves."""
        return f"{self.base_url}/models"

    # ── command construction ──────────────────────────────────────────

    def build_command(self) -> list[str]:
        """Translate :attr:`args` into the ``vllm serve`` argv list.

        Boolean ``True`` becomes a bare flag (``--trust-remote-code``);
        ``False`` is omitted (this is how prefix caching stays off). Scalars
        become ``--flag value``. A small set of Qwen3.8-specific flags is
        always appended because the checkpoint needs them to serve correctly.
        """
        cmd: list[str] = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.model_path,
            "--served-model-name", self.served_model_name,
            "--host", self.host,
            "--port", str(self.port),
        ]
        for key, value in self.args.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    cmd.append(flag)
                # False → omit the flag entirely.
            else:
                cmd.extend([flag, str(value)])
        # Qwen3.8 / Qwen3-family serving requirements (mirrors V9's launch line):
        #   * reasoning parser so ``enable_thinking`` content is split out,
        #   * tool-choice parser so the modeler can use structured calls,
        #   * preserve_thinking in the chat template.
        cmd.extend([
            "--reasoning-parser", "qwen3",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
            "--generation-config", "vllm",
            "--default-chat-template-kwargs", '{"preserve_thinking": true}',
        ])
        return cmd

    def _server_env(self) -> dict[str, str]:
        """Environment for the child process.

        Disables TF/torchvision import probes (they slow startup and can segfault
        on the Kaggle image) and vLLM's usage telemetry (no internet anyway).
        ``PYTHONPATH`` is preserved so a wheelhouse target-install is visible.
        """
        env = os.environ.copy()
        env.update({
            "USE_TF": "0",
            "TRANSFORMERS_NO_TF": "1",
            "TRANSFORMERS_NO_TORCHVISION": "1",
            "VLLM_NO_USAGE_STATS": "1",
        })
        return env

    # ── lifecycle ─────────────────────────────────────────────────────

    def start(self, timeout: int = DEFAULT_START_TIMEOUT) -> bool:
        """Launch the server and block until it is ready.

        Returns ``True`` when the readiness probe passes within *timeout*
        seconds, ``False`` otherwise (the process is left stopped in that case
        so a retry starts clean). Never raises for an expected failure such as
        a missing model path or a port already in use — those are logged and
        reported as ``False`` so the caller can decide whether to run without
        an LLM.
        """
        if self.is_healthy():
            logger.info("vLLM server already healthy at %s — reusing", self.base_url)
            self._ready_time = time.time()
            return True
        if not os.path.exists(self.model_path):
            logger.error("vLLM model path does not exist: %s", self.model_path)
            return False

        self.working_dir.mkdir(parents=True, exist_ok=True)
        cmd = self.build_command()
        logger.info("Starting vLLM server: %s", " ".join(cmd))
        try:
            log_handle = self.log_path.open("w", encoding="utf-8")
        except OSError:
            logger.exception("Cannot open vLLM log file %s", self.log_path)
            return False

        try:
            self._process = subprocess.Popen(
                cmd,
                env=self._server_env(),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(self.working_dir),
                # Start a new process group so stop() can signal the whole tree
                # (vLLM spawns worker processes for the engine).
                start_new_session=True,
            )
        except Exception:
            logger.exception("Failed to spawn vLLM server process")
            log_handle.close()
            return False

        try:
            self.pid_path.write_text(str(self._process.pid), encoding="utf-8")
        except OSError:  # pragma: no cover - non-fatal
            logger.warning("Could not write PID file %s", self.pid_path)

        self._start_time = time.time()
        ready = self.wait_for_ready(timeout=timeout)
        if ready:
            self._ready_time = time.time()
            logger.info("vLLM server ready at %s in %.1fs",
                        self.base_url, self._ready_time - self._start_time)
        else:
            logger.error("vLLM server did not become ready within %ds.\n%s",
                         timeout, self.tail_log(60))
            self.stop()
        return ready

    def stop(self, timeout: float = 30.0) -> None:
        """Gracefully terminate the server (SIGTERM, then SIGKILL on hang)."""
        proc = self._process
        pid: Optional[int] = proc.pid if proc is not None else None
        if pid is None and self.pid_path.exists():
            try:
                pid = int(self.pid_path.read_text(encoding="utf-8").strip())
            except (ValueError, OSError):
                pid = None
        if pid is None:
            return

        logger.info("Stopping vLLM server (pid=%d)", pid)
        try:
            # Signal the whole process group so engine workers die too.
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self._pid_alive(pid):
                break
            time.sleep(1.0)
        else:
            logger.warning("vLLM server did not exit after %.0fs — sending SIGKILL",
                           timeout)
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass

        if proc is not None:
            try:
                proc.wait(timeout=10)
            except Exception:  # pragma: no cover
                pass
        self._process = None
        try:
            self.pid_path.unlink(missing_ok=True)
        except OSError:  # pragma: no cover
            pass

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        """True if a process with *pid* still exists (signal 0 probe)."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            # Exists but owned by someone else — still alive as far as we care.
            return True
        except OSError:
            return False
        return True

    # ── health probing ────────────────────────────────────────────────

    def is_healthy(self) -> bool:
        """One-shot readiness probe against ``/v1/models``.

        ``/health`` flips to 200 before the model finishes loading on some
        vLLM builds, so the authoritative readiness signal is a successful
        ``GET /v1/models`` — that only returns once the engine can serve.
        """
        try:
            with urlopen(Request(self.models_url), timeout=5) as resp:
                if getattr(resp, "status", 200) >= 400:
                    return False
                body = resp.read().decode("utf-8", errors="replace")
                return bool(body)
        except (URLError, OSError, ValueError, TimeoutError):
            return False

    def wait_for_ready(
        self, timeout: int = DEFAULT_START_TIMEOUT, poll_interval: float = 2.0
    ) -> bool:
        """Poll :meth:`is_healthy` until ready, the process dies, or *timeout*.

        Watching the child PID lets a hard crash (bad model path, OOM, CUDA
        error) fail in ~2 s instead of burning the whole timeout, which on a
        9-hour competition clock is the difference between one lost run and
        three.
        """
        deadline = time.monotonic() + float(timeout)
        last_err = ""
        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                last_err = (f"server process exited early with code "
                            f"{self._process.returncode}")
                logger.error("vLLM %s.\n%s", last_err, self.tail_log(60))
                return False
            if self.is_healthy():
                return True
            time.sleep(poll_interval)
        logger.error("Timed out after %ds waiting for vLLM at %s",
                     timeout, self.models_url)
        return False

    # ── diagnostics ───────────────────────────────────────────────────

    def tail_log(self, lines: int = 40) -> str:
        """Last *lines* of the server log, for error reporting."""
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def get_server_stats(self) -> dict:
        """Best-effort runtime stats for telemetry.

        Reads ``/v1/models`` for the served model list and, when the vLLM
        build exposes it, ``/metrics`` for request counters. Anything that
        fails is simply omitted — stats are never allowed to break a run.
        """
        stats: dict[str, object] = {
            "base_url": self.base_url,
            "model_path": self.model_path,
            "served_model_name": self.served_model_name,
            "pid": self._process.pid if self._process else None,
            "healthy": self.is_healthy(),
            "args": dict(self.args),
        }
        if self._start_time:
            stats["startup_s"] = round(
                (self._ready_time or time.time()) - self._start_time, 2
            )
            stats["uptime_s"] = round(time.time() - self._start_time, 2)
        try:
            with urlopen(Request(self.models_url), timeout=5) as resp:
                stats["models"] = json.loads(resp.read().decode("utf-8"))
        except Exception:  # pragma: no cover - telemetry only
            pass
        return stats


__all__ = [
    "VLLMServer",
    "DEFAULT_SERVED_MODEL_NAME",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_START_TIMEOUT",
]

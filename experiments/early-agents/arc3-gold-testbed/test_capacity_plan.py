"""Tests for the Kaggle setup script's model audit and capacity plan.

The two functions under test live inside the ``_DUCK_VLLM_SETUP_SCRIPT`` raw
string, so they cannot be imported. Rather than copy them (which would let the
copy and the real thing drift), this test slices the *live* source out of
``duck_kaggle_setup_command()`` and executes exactly that text. If someone edits
the embedded script, this test runs the edited code.

Why these two functions matter:
  * audit_model_attachment  -> a partial 31 GB attachment must fail in seconds,
    not after vLLM install + model load, which is where GPU quota dies.
  * report_capacity_plan    -> turns/game is the score multiplier (V9 section
    1.7). The plan has to read config.json, because Qwen3.8 is a hybrid-attention
    checkpoint where only 16 of 64 layers cache K/V; assuming a dense model
    over-states KV by ~4x and makes the concurrency budget look hopeless.

Run with:
    bash _wsl_test.sh test_capacity_plan.py
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from inference.framework import kaggle as kg

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


QWEN38_TEXT_CONFIG = {
    "num_hidden_layers": 64,
    "full_attention_interval": 4,
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "max_position_embeddings": 262144,
}


def _load_embedded_functions(vllm_extra_args: list[str], max_model_len: int) -> dict:
    """Slice the audit + capacity-plan block out of the live setup script and exec it."""
    script = kg.duck_kaggle_setup_command(
        kg.DuckKaggleVllmConfig(model_source=kg.DEFAULT_QWEN38_MODEL_SOURCE)
    )
    py = script[script.index("\n", script.index("<<'PYSETUP'")) + 1:]
    py = py[: py.index("\nPYSETUP")]
    start = py.index("def audit_model_attachment(")
    end = py.index("audit_model_attachment(MODEL_PATH)")
    block = py[start:end]
    ns: dict = {
        "json": json,
        "subprocess": subprocess,
        "Path": Path,
        "VLLM_EXTRA_ARGS": list(vllm_extra_args),
        "VLLM_MAX_MODEL_LEN": max_model_len,
    }
    exec(compile(block, "<embedded-block>", "exec"), ns)  # noqa: S102 - executing our own source
    return ns


def _fake_model_dir(tmp: Path, *, shards: int = 4, omit_last: bool = False,
                    text_config: dict | None = None) -> Path:
    model = tmp / "model"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(
        json.dumps({"text_config": text_config or QWEN38_TEXT_CONFIG}), encoding="utf-8"
    )
    (model / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    names = [f"model-layers-{i:05d}-of-{shards:05d}.safetensors" for i in range(1, shards + 1)]
    for index, name in enumerate(names):
        if omit_last and index == len(names) - 1:
            continue
        (model / name).write_bytes(b"0" * 1024)
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer.%d.w" % i: name for i, name in enumerate(names)}}),
        encoding="utf-8",
    )
    return model


def test_complete_attachment_passes() -> None:
    import tempfile
    ns = _load_embedded_functions([], 65536)
    with tempfile.TemporaryDirectory() as tmp:
        model = _fake_model_dir(Path(tmp))
        try:
            ns["audit_model_attachment"](model)
            check("complete attachment passes the audit", True)
        except Exception as exc:  # noqa: BLE001
            check("complete attachment passes the audit", False, repr(exc))


def test_partial_attachment_fails_fast() -> None:
    import tempfile
    ns = _load_embedded_functions([], 65536)
    with tempfile.TemporaryDirectory() as tmp:
        model = _fake_model_dir(Path(tmp), omit_last=True)
        try:
            ns["audit_model_attachment"](model)
            check("missing shard is rejected", False, "no error raised")
        except FileNotFoundError as exc:
            check("missing shard is rejected", "absent" in str(exc), str(exc)[:90])
        (model / "tokenizer.json").unlink()
        try:
            ns["audit_model_attachment"](model)
            check("missing tokenizer is rejected", False, "no error raised")
        except FileNotFoundError:
            check("missing tokenizer is rejected", True)


def test_kv_plan_reads_hybrid_attention() -> None:
    import tempfile
    ns = _load_embedded_functions([], 65536)
    with tempfile.TemporaryDirectory() as tmp:
        model = _fake_model_dir(Path(tmp))
        plan = ns["model_kv_plan"](model)
        check("hybrid layers counted, not all 64",
              plan["full_attention_layers"] == 16 and plan["num_hidden_layers"] == 64,
              str(plan))

    # bf16 KV by default
    ns16 = _load_embedded_functions([], 65536)
    ns8 = _load_embedded_functions(["--kv-cache-dtype", "fp8"], 65536)
    with tempfile.TemporaryDirectory() as tmp:
        model = _fake_model_dir(Path(tmp))
        import io
        import contextlib
        for ns, expected, label in ((ns16, 65536, "bf16 KV = 64 KB/token"),
                                    (ns8, 32768, "fp8 KV = 32 KB/token")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ns["report_capacity_plan"](model)
            line = [l for l in buf.getvalue().splitlines() if l.startswith("CAPACITY PLAN {")]
            check(f"capacity plan emitted ({label})", bool(line))
            if line:
                report = json.loads(line[0][len("CAPACITY PLAN "):])
                check(f"kv bytes/token correct ({label})",
                      report["kv_bytes_per_token"] == expected,
                      str(report["kv_bytes_per_token"]))


def test_dense_model_fallback() -> None:
    import tempfile
    ns = _load_embedded_functions([], 65536)
    dense = {"num_hidden_layers": 64, "num_attention_heads": 24,
             "num_key_value_heads": 8, "hidden_size": 4096}
    with tempfile.TemporaryDirectory() as tmp:
        model = _fake_model_dir(Path(tmp), text_config=dense)
        plan = ns["model_kv_plan"](model)
        # no full_attention_interval -> every layer caches KV; head_dim derived
        check("dense checkpoint uses all layers",
              plan["full_attention_layers"] == 64 and plan["head_dim"] == 170,
              str(plan))


if __name__ == "__main__":
    test_complete_attachment_passes()
    test_partial_attachment_fails_fast()
    test_kv_plan_reads_hybrid_attention()
    test_dense_model_fallback()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all capacity-plan checks passed")

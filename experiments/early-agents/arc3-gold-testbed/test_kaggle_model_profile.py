"""Regression tests for the Qwen3.8 Kaggle Model attachment path.

Context: ARC-AGI-3 evaluation has no internet, so the served checkpoint must be
attached to the notebook. Kaggle offers two forms of the same Qwen3.8-27B-FP8
weights and the launcher originally supported only one of them:

    dataset_sources -> "owner/slug"
    model_sources   -> "owner/model-slug/framework/variation-slug/version"

The Kaggle Model form is repacked into 16 shards (vs 66) and mounts faster; it
is also what the copied public notebook used. These tests pin down that

  * the profile switch selects the Model form and drops the dataset duplicate,
  * the ref is emitted verbatim into kernel-metadata.json,
  * a malformed ref is rejected at build time, not at upload time,
  * the rendered setup script stays valid Python.

Run with:
    bash _wsl_test.sh test_kaggle_model_profile.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from inference.framework import kaggle as kg
from taaf import deploy_kaggle as dk

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


QWEN38 = "foysalemonshanto/qwen3-8-27b-fp8-repacked-v1/PyTorch/hf-fp8/1"


def test_model_ref_normalisation() -> None:
    check("5-part ref passes through", dk.normalize_model_ref(QWEN38) == QWEN38)
    url = "https://www.kaggle.com/models/foysalemonshanto/qwen3-8-27b-fp8-repacked-v1/PyTorch/hf-fp8/1"
    check("model URL reduces to the same ref", dk.normalize_model_ref(url) == QWEN38)
    for bad in ("owner/slug", "a/b/c/d", "owner/slug/fw/var/1/2"):
        try:
            dk.normalize_model_ref(bad)
            check(f"malformed ref rejected ({bad})", False, "no error raised")
        except ValueError:
            check(f"malformed ref rejected ({bad})", True)


def test_profile_switch_selects_model_form() -> None:
    off = kg.DuckKaggleVllmConfig()
    on = kg.DuckKaggleVllmConfig(
        model_source=kg.DEFAULT_QWEN38_MODEL_SOURCE,
        served_model_name=kg.DEFAULT_QWEN38_SERVED_MODEL_NAME,
    )
    check("default keeps the Qwen3.6 dataset form", off.model_source == "")
    check(
        "default still attaches the Qwen3.6 model dataset",
        kg.DEFAULT_QWEN_MODEL_DATASET_SOURCE in kg.duck_kaggle_dataset_sources(off),
    )
    datasets_on = kg.duck_kaggle_dataset_sources(on)
    check(
        "Qwen3.8 profile drops the dataset duplicate of the same weights",
        kg.DEFAULT_QWEN_MODEL_DATASET_SOURCE not in datasets_on,
        str(datasets_on),
    )
    check(
        "Qwen3.8 profile still attaches the wheelhouse",
        kg.DEFAULT_VLLM_WHEELHOUSE_DATASET_SOURCE in datasets_on,
    )
    check("off profile exposes no model source", kg.duck_kaggle_model_sources(off) == [])
    check("on profile exposes exactly the Qwen3.8 model", kg.duck_kaggle_model_sources(on) == [QWEN38])


def test_env_profile_defaults() -> None:
    import os
    from inference.framework import solver as sv

    saved = os.environ.get("ARC3_KAGGLE_MODEL_PROFILE")
    try:
        os.environ.pop("ARC3_KAGGLE_MODEL_PROFILE", None)
        check("no env -> Qwen3.6 defaults", sv._default_kaggle_model_source() == ""
              and sv._default_kaggle_served_model_name() == kg.DEFAULT_SERVED_MODEL_NAME)
        os.environ["ARC3_KAGGLE_MODEL_PROFILE"] = "qwen3.8"
        check("env profile -> Qwen3.8 model", sv._default_kaggle_model_source() == QWEN38)
        check("env profile -> Qwen3.8 served name",
              sv._default_kaggle_served_model_name() == kg.DEFAULT_QWEN38_SERVED_MODEL_NAME)
        check("solver exposes the kaggle_model_sources property",
              isinstance(getattr(sv.HarnessSolver, "kaggle_model_sources", None), property))
    finally:
        if saved is None:
            os.environ.pop("ARC3_KAGGLE_MODEL_PROFILE", None)
        else:
            os.environ["ARC3_KAGGLE_MODEL_PROFILE"] = saved


def test_setup_script_still_compiles() -> None:
    for cfg in (
        kg.DuckKaggleVllmConfig(),
        kg.DuckKaggleVllmConfig(
            model_source=QWEN38,
            served_model_name=kg.DEFAULT_QWEN38_SERVED_MODEL_NAME,
        ),
    ):
        script = kg.duck_kaggle_setup_command(cfg)
        start = script.index("<<'PYSETUP'")
        body = script[script.index("\n", start) + 1:]
        py = body[: body.index("\nPYSETUP")]
        try:
            compile(py, "<setup>", "exec")
            ok = True
            detail = ""
        except SyntaxError as exc:  # pragma: no cover - would be a build break
            ok, detail = False, str(exc)
        check(f"setup script compiles (model_source={bool(cfg.model_source)})", ok, detail)
        check(
            f"setup script carries the model ref (model_source={bool(cfg.model_source)})",
            ("resolve_kaggle_model_path" in py) and (repr(str(cfg.model_source)) in py),
        )


def test_kernel_metadata_carries_model_sources() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dk._write_kernel_bundle(
            bundle_dir=Path(tmp) / "kernel",
            kernel_id="someone/kernel-slug",
            kernel_title="Kernel Slug",
            dataset_sources=["owner/wheelhouse"],
            kernel_sources=[],
            model_sources=[QWEN38],
            private=True,
            enable_gpu=True,
            enable_internet=False,
            accelerator="gpu_rtx6000",
            run_as_submission=True,
        )
        meta = json.loads((Path(tmp) / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
        check("kernel-metadata.json emits model_sources", meta.get("model_sources") == [QWEN38],
              str(meta.get("model_sources")))
        check("dataset_sources untouched", meta.get("dataset_sources") == ["owner/wheelhouse"])
        check("competition source present", meta.get("competition_sources") == [dk.COMPETITION_SLUG])


def test_run_knobs_are_baked_in() -> None:
    """Run-level knobs must be substituted at build time, not read in-notebook.

    Regression: the first two GPU runs asked for ARC3_KAGGLE_SMOKE_GAMES=0 and
    still played only 3 of 25 games, because the value was read from
    os.environ *inside* the notebook (Kaggle's environment) instead of being
    baked into the rendered setup script from the launching shell.
    """
    import os
    import re

    saved = {k: os.environ.get(k) for k in
             ("ARC3_KAGGLE_SMOKE_GAMES", "ARC3_EXPECTED_REQUEST_S",
              "ARC3_ANALYZER_SEED_MODE", "LOCAL_ANALYZER_REASONING_EFFORT")}
    try:
        os.environ["ARC3_KAGGLE_SMOKE_GAMES"] = "0"
        os.environ["ARC3_EXPECTED_REQUEST_S"] = "110"
        os.environ["ARC3_ANALYZER_SEED_MODE"] = "deterministic"
        os.environ["LOCAL_ANALYZER_REASONING_EFFORT"] = "medium"
        script = kg.duck_kaggle_setup_command(
            kg.DuckKaggleVllmConfig(model_source=kg.DEFAULT_QWEN38_MODEL_SOURCE)
        )
        py = script[script.index("\n", script.index("<<'PYSETUP'")) + 1:]
        py = py[: py.index("\nPYSETUP")]
        check("smoke knob baked in", "'ARC3_KAGGLE_SMOKE_GAMES': '0'" in py,
              "not found")
        check("expected-request prior baked in", "'ARC3_EXPECTED_REQUEST_S': '110'" in py)
        check("seed mode baked in", "'ARC3_ANALYZER_SEED_MODE': 'deterministic'" in py)
        check("reasoning effort baked in",
              "'LOCAL_ANALYZER_REASONING_EFFORT': 'medium'" in py)
        leftovers = re.findall(r"__ARC3_[A-Z_]+__", py)
        check("no unsubstituted run-level placeholders", not leftovers, str(leftovers))
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_vllm_profiles() -> None:
    """Named serving profiles must expand to concrete, documented flags."""
    legacy = kg.duck_vllm_profile("")
    check("empty profile keeps prefix caching", legacy["prefix_caching"] is True)
    check("empty profile adds no extra flags", tuple(legacy["extra"]) == ())

    low = kg.duck_vllm_profile("low_latency")
    check("low_latency drops prefix caching", low["prefix_caching"] is False)
    extra = list(low["extra"])
    check("low_latency enables MTP-1",
          extra[:2] == ["--speculative-config", kg.MTP_SPECULATIVE_CONFIG],
          str(extra))
    check("low_latency keeps num_speculative_tokens=1", '"num_speculative_tokens": 1' in kg.MTP_SPECULATIVE_CONFIG)
    check("low_latency caps cuda-graph capture", "--max-cudagraph-capture-size" in list(low["cudagraph"]))

    high = kg.duck_vllm_profile("throughput")
    check("throughput keeps prefix caching", high["prefix_caching"] is True)
    check("throughput adds no MTP", tuple(high["extra"]) == ())

    try:
        kg.duck_vllm_profile("nonsense")
        check("unknown profile is rejected", False, "no error raised")
    except ValueError:
        check("unknown profile is rejected", True)

    # The rendered script must actually carry (or omit) the flags.
    low_script = kg.duck_kaggle_setup_command(
        kg.DuckKaggleVllmConfig(model_source=kg.DEFAULT_QWEN38_MODEL_SOURCE,
                                vllm_profile="low_latency")
    )
    high_script = kg.duck_kaggle_setup_command(
        kg.DuckKaggleVllmConfig(model_source=kg.DEFAULT_QWEN38_MODEL_SOURCE,
                                vllm_profile="throughput")
    )
    check("low_latency script omits prefix caching",
          "--enable-prefix-caching" not in low_script)
    check("low_latency script carries the MTP config",
          "num_speculative_tokens" in low_script)
    check("throughput script keeps prefix caching",
          "--enable-prefix-caching" in high_script)
    check("profile knobs leave no placeholders",
          "__VLLM_PROFILE_ARGS__" not in low_script)


if __name__ == "__main__":
    test_model_ref_normalisation()
    test_profile_switch_selects_model_form()
    test_env_profile_defaults()
    test_setup_script_still_compiles()
    test_kernel_metadata_carries_model_sources()
    test_run_knobs_are_baked_in()
    test_vllm_profiles()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all Kaggle model-profile checks passed")

# Top-team public model and serving follow-up

Checked October 30, 2026, Asia/Shanghai, against public Kaggle model and dataset listings, descriptions, file manifests, and selected small source files. No model weights were downloaded. Team membership refers to the October 29 public leaderboard snapshot. A published artifact proves ownership and its stated contents, not that it produced the team's current score.

## The outside claim

[Sergei Makarov's research notes](https://makaroff.ai/) were updated October 16, 2026. They state that the leading teams whose artifacts the author inspected train their own models. The note names neither those teams nor their training data, checkpoints, or evidence, and withholds its configurations and measurements. Treat it as the author's observation, not as independent proof that any particular current leader trained its ARC model or that every top team did so.

## Yi-Chia Chen / Fields Model

The public owner listing for `threerabbits` contains three 32B/DFlash models updated June 24: [OPD 32B W4A16](https://www.kaggle.com/models/threerabbits/opd-32b-v33-s200-gptq-w4a16), [DFlash draft](https://www.kaggle.com/models/threerabbits/dflash-32b-draft-v2test-phasel), and [INT4-MLP DFlash draft](https://www.kaggle.com/models/threerabbits/dflash-32b-draft-v2test-phasel-int4mlp). Their descriptions do not identify ARC-AGI-3 training.

The public [Proof Pilot source dataset](https://www.kaggle.com/datasets/threerabbits/proof-pilot-code), its `kaggle_deploy/final/README.md`, and the metadata of the associated [Proof Pilot notebook](https://www.kaggle.com/code/threerabbits/submission-32b-fix4) explicitly associate these models with the **AI Mathematical Olympiad Proof Pilot**, a different competition. The README describes an offline single-RTX-PRO-6000 OLmo3 32B proof system, W4A8/W4A16 serving, and a `soft-distill-32b` configuration. Its file manifest contains a `soft-distill-32b-gptq-w4a16` quantization recipe. This is evidence of publicly documented prior proof-model and serving work, not evidence of ARC-specific distillation, training data, weights, or the method behind 75.56. No public ARC-specific model or dataset was identified under this account in the listings checked.

## Tufa Labs

The public model listings for its six listed members returned no model entries. Member `driessmit1` published a [Qwen3.6-27B-FP8 snapshot](https://www.kaggle.com/datasets/driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot), whose description identifies it as a snapshot of `vrfai/Qwen3.6-27B-FP8` revision `076636763143ca2b7cf0d66e16a09c2a0a689dfa`, recreated October 5 from the upstream source. That is a documented upstream mirror, not a disclosed ARC-trained checkpoint. The same account lists [Qwen3.8-27B-FP8](https://www.kaggle.com/datasets/driessmit1/qwen3-8-27b-fp8-hf-017b9c7a), but its dataset description does not establish training provenance.

The [ARC3 vLLM H100 wheelhouse](https://www.kaggle.com/datasets/driessmit1/arc3-vllm-h100-wheelhouse-v3) describes an offline Python 3.12 stack with vLLM 0.19.0, PyTorch 2.10.0, FlashInfer 0.6.6, and CUDA 12.8. Its H100 label is not proof of RTX PRO 6000 compatibility. None of these public artifacts establishes Tufa's current model, training, serving configuration, or 70.02 submission.

## Team Turducken

The public [Flash-Next serving package A](https://www.kaggle.com/datasets/sonphamorg/arc3-flashnext-serving-part-a-v1), [B](https://www.kaggle.com/datasets/sonphamorg/arc3-flashnext-serving-part-b-v1), and [C](https://www.kaggle.com/datasets/sonphamorg/arc3-flashnext-serving-part-c-v1) are owned by team member `sonphamorg`; their public metadata also lists `keithtyser` and `markbarney` as collaborators. The descriptions identify the model as `RadixArk/Qwen3.8-Flash-Next-NVFP4`, revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`, with NVFP4 routed experts and ten FP8 PLE tensors deterministically converted to BF16. They describe an offline deployment package, not training or distillation.

The separately published [FP8 PLE package](https://www.kaggle.com/datasets/sonphamorg/arc3-flashnext-ple-fp8-v1) says it contains the original ten upstream FP8 PLE shards and index, byte-identical to the pinned RadixArk mirror. Its description claims that using those shards with its SGLang kit avoids reading roughly 51 GB versus the BF16 PLE copy. This is an author-provided packaging claim; hardware compatibility and score effects were not tested.

Member `keithtyser` published a [Duck NVFP4 MTP source bundle](https://www.kaggle.com/datasets/keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1) and [offline vLLM runtime](https://www.kaggle.com/datasets/keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1). The public `serving_setup.py` pins the same RadixArk revision and declares defaults of 28 vLLM maximum sequences, a 32,768-token model context, 8,192 batched tokens, 0.92 GPU memory utilization, three MTP speculative tokens, asynchronous scheduling, and chunked prefill. These values are environment-overridable; they are source defaults, not a verified effective configuration, throughput result, or current 56.02 submission. The source references a separate Kaggle model path; a direct metadata lookup for that previously published model returned HTTP 403, so its present accessibility was not established and no further access was attempted.

## Additional public candidate: xz

The public model listing for fourth-place member `xiaoz259` includes [Qwen3.8-Flash-Next W4A16 Intel PLE19](https://www.kaggle.com/models/xiaoz259/qwen3.8-flash-next-w4a16-intel-ple19), updated October 25, 2026. Its description links to [Intel's AutoRound Qwen3.8-Flash-Next W4A16 model](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound); the Kaggle instance reports 181,240,188,012 uncompressed bytes and its license field says `Other`. The metadata does not explain `PLE19`, provide training data, document offloading or an RTX PRO 6000 launch configuration, or establish any relationship to the team's 52.95 score. A file-list request returned HTTP 404, so the payload and reproducibility remain unverified. The reported package size exceeds 96 GB; the actual loaded weight size and GPU placement or offloading requirements have not been verified.

## Limits

The public artifacts checked disclose older fixed-model deployments, packaging, and tunable serving defaults. They do not identify an ARC-specific trained or distilled checkpoint used by any of these current teams. Absence from these public account listings does not establish that no such work exists. No private kernels, private submissions, or weights were accessed; the only write from this follow-up is this report.

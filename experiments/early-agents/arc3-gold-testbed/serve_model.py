#!/usr/bin/env python3
"""Which term dominates a decode step, and does that explain the measurement?

A decode step has two memory costs, and only one of them is constant:

  1. weights -- every step reads the whole model once, independent of batch;
  2. attention -- every step reads the whole KV of every resident sequence, so it
     grows linearly with BOTH batch and context length.

    t_step  = (weight_bytes + kv_bytes_per_token * batch * context) / bandwidth
    tok/s   = batch / t_step

Because term 2 scales with context, throughput necessarily decays within a run as
contexts grow -- which is exactly what the engine log shows (800 -> 318 tok/s
while `GPU KV cache usage` went 14.5% -> 63.7%). This tool sizes both terms and
says which one the fix has to attack.

Usage:
    serve_model.py [--batch 25]
"""
from __future__ import annotations

import argparse

WEIGHT_BYTES = 27e9                 # Qwen3.8-27B, FP8
BANDWIDTH = 1.79e12                 # RTX PRO 6000 Blackwell, published peak
# 16 full-attention layers, 4 KV heads, head_dim 256, K and V, 1 byte at fp8.
KV_BYTES_PER_TOKEN = 16 * 4 * 256 * 2 * 1
# Effective fraction of peak a decode kernel reaches.
EFFICIENCY = 0.65


def step_ms(batch: int, context: int, *, kv: int = KV_BYTES_PER_TOKEN) -> float:
    total = WEIGHT_BYTES + kv * batch * context
    return total / (BANDWIDTH * EFFICIENCY) * 1e3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=25)
    args = ap.parse_args()

    print("=" * 92)
    print("DECODE STEP COST MODEL")
    print("=" * 92)
    print(f"  weights                : {WEIGHT_BYTES/1e9:.1f} GB per step (constant)")
    print(f"  KV bytes/token/seq     : {KV_BYTES_PER_TOKEN:,}"
          f"  (16 full-attn layers, fp8)")
    print(f"  peak bandwidth         : {BANDWIDTH/1e12:.2f} TB/s"
          f"  x {EFFICIENCY:.0%} effective")
    print(f"  batch                  : {args.batch}")

    print(f"\n  {'context/seq':>12}{'kv total':>12}{'step ms':>10}{'tok/s bound':>13}"
          f"{'weight share':>14}")
    for ctx in (2_000, 6_000, 12_000, 24_000, 47_000, 64_000):
        kv_total = KV_BYTES_PER_TOKEN * args.batch * ctx
        ms = step_ms(args.batch, ctx)
        print(f"  {ctx:>12,}{kv_total/1e9:>11.1f}G{ms:>10.1f}"
              f"{args.batch/ms*1e3:>13,.0f}{WEIGHT_BYTES/(WEIGHT_BYTES+kv_total):>13.0%}")

    print("\n  MEASURED (c-conc25 vLLM log, batch 25 of 25 pinned):")
    for label, ctx, tok in (("start of run", 12_000, 800),
                            ("end of run", 47_000, 318)):
        bound = args.batch / step_ms(args.batch, ctx) * 1e3
        print(f"    KV implies ~{ctx:>6,} tok/seq ({label:<12})"
              f" -> bound {bound:>6,.0f} tok/s, measured {tok:>4} "
              f"= {tok/bound:>4.0%} of it")

    print("\n  READING")
    print("  * The weight term alone bounds this shape at "
          f"{args.batch/step_ms(args.batch, 0)*1e3:,.0f} tok/s; no serving flag can")
    print("    beat that, so it is the hard ceiling for a 27 GB model on this card.")
    print("  * The attention term overtakes the weight term somewhere around "
          f"{WEIGHT_BYTES/(KV_BYTES_PER_TOKEN*args.batch):,.0f}")
    print("    tokens of context per sequence. Past that point throughput decays")
    print("    with context, and the only fixes are fewer resident tokens per")
    print("    sequence (shorter context, --no-enable-prefix-caching so evicted")
    print("    prefixes do not stay allocated) or fewer tokens per decoded step")
    print("    (speculative decoding: several tokens per weight read).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

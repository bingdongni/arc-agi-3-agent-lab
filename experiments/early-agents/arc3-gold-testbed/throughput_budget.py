"""Turn the serving knobs into expected score, before spending a GPU hour.

Two measured facts make this arithmetic:

1. turns/game = (wall_clock_s * concurrency) / (n_games * seconds_per_turn)
   9 h, 28 concurrent, 110 games, ~140 s/turn -> ~59 turns/game, which matches
   the recorded runs' 56-62 requests per game.

2. depth_model.py (calibrated on the recorded public run: it predicts 5.25 for
   the configuration that actually scored 5.35) is close to linear in
   turns/game over the observed range: score ~= 0.09 * turns/game on the
   25-public-game scale (40->3.62, 59->5.25, 90->7.97, 120->10.80,
   160->14.88, 200->19.34).

So the whole throughput lever reduces to one number: seconds per turn.
This is a planning aid, not a private-score prediction.

Usage:
    python throughput_budget.py
"""
from __future__ import annotations

import argparse

SLOPE = 0.0896          # score per turn/game, fitted from depth_model.py
LO, HI = 40, 200        # turns/game range the fit was validated on


def kv_ceiling(args, seq_len: float | None = None) -> int:
    """Upper bound on concurrent sequences from the KV cache alone.

    Qwen3.8-27B-FP8 is a HYBRID checkpoint: 64 layers, but only every 4th is a
    full-attention layer that caches K/V (48 are linear attention with a
    constant-size state). At fp8 KV that is
        16 layers * 2 (K,V) * 4 kv-heads * 256 head_dim * 1 byte = 32 KB/token
    against ~64 KB/token for a dense 64-layer bf16-KV model, i.e. ~4x the KV
    capacity for the same VRAM. That is why the 27B FP8 checkpoint, not the
    180B MoE, is the throughput-optimal choice here.

    ``seq_len`` defaults to max_model_len, which is the *worst case* (every
    sequence pinned at the cap). vLLM allocates KV in paged blocks as tokens are
    actually produced, so the realised ceiling is governed by the typical
    prompt+output length -- see the two numbers printed by main().
    """
    budget = args.vram_gb * args.util - args.weights_gb - args.overhead_gb
    if budget <= 0 or args.kv_bytes_per_token <= 0:
        return 0
    eff = float(seq_len if seq_len else args.max_model_len)
    return int(budget * (1024 ** 3) / args.kv_bytes_per_token / eff)


def _table(args, concurrency: int) -> None:
    wall = args.hours * 3600.0
    head = f"{'s/turn':>7s}" + "".join(f"{'C=' + str(c):>16s}" for c in args.concurrency)
    print(head)
    print(f"{'':>7s}" + "".join(f"{'turns':>8s}{'score':>8s}" for _ in args.concurrency))
    for t in args.seconds_per_turn:
        row = f"{t:>7.0f}"
        for c in args.concurrency:
            tpg = wall * c / (args.games * t)
            row += f"{tpg:>8.0f}{SLOPE * tpg:>8.1f}"
        print(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=9.0)
    ap.add_argument("--games", type=int, default=110)
    ap.add_argument("--baseline-score", type=float, default=5.35)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[16, 24, 28, 32])
    ap.add_argument("--seconds-per-turn", type=float, nargs="+",
                    default=[140, 110, 90, 70, 55, 45, 35])
    # KV ceiling inputs (defaults = RTX Pro 6000 + Qwen3.8-27B-FP8 + fp8 KV)
    ap.add_argument("--vram-gb", type=float, default=96.0)
    ap.add_argument("--weights-gb", type=float, default=30.89,
                    help="Qwen3.8-27B-FP8 is 30.89 GB on Kaggle; Qwen3.6-27B-FP8 ~27 GB")
    ap.add_argument("--kv-bytes-per-token", type=int, default=32768,
                    help="32768 = Qwen3.8 hybrid @ fp8 KV; 65536 = same @ bf16 KV")
    ap.add_argument("--util", type=float, default=0.90, help="--gpu-memory-utilization")
    ap.add_argument("--overhead-gb", type=float, default=2.0,
                    help="activations + CUDA graphs + fragmentation allowance")
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--typical-seq-len", type=int, default=24576,
                    help="prompt+output a sequence really uses; the harness runs ~20k "
                         "input and a few k output, so this is far below max-model-len")
    args = ap.parse_args()

    budget = args.vram_gb * args.util - args.weights_gb - args.overhead_gb
    worst = kv_ceiling(args)
    typical = kv_ceiling(args, args.typical_seq_len)
    print(f"KV CEILING: vram {args.vram_gb:g} GB x util {args.util:g} - weights "
          f"{args.weights_gb:g} GB - overhead {args.overhead_gb:g} GB = {budget:.1f} GB budget")
    print(f"            {args.kv_bytes_per_token:,} B/token -> "
          f"{int(budget * 1024**3 / args.kv_bytes_per_token):,} tokens")
    print(f"            worst case (every seq at {args.max_model_len:,}): "
          f"{worst} concurrent sequences")
    print(f"            typical    (every seq at {args.typical_seq_len:,}): "
          f"{typical} concurrent sequences  <- the number to plan against")
    print(f"            (KV is a ceiling: --max-num-seqs, prefill compute and queueing")
    print(f"             decide realised concurrency, so measure TTFT.)\n")


    wall = args.hours * 3600.0
    print(f"wall {args.hours:g} h | {args.games} games | "
          f"score ~= {SLOPE:.4f} * turns (fit valid {LO}-{HI} turns)")
    print(f"current local baseline = {args.baseline_score:.2f}\n")

    _table(args, args.concurrency)
    print(f"{'':>7s}  (* outside the validated turn range; treat as extrapolation)")

    # What the KV ceiling actually allows, and what that would score.
    ceiling = typical
    if ceiling:
        for label, concurrency in (("current", 28), ("KV typical", ceiling)):
            turns = wall * concurrency / (args.games * 90.0)
            print(f"  {label:<12} C={concurrency:<4} 90 s/turn -> {turns:6.0f} turns -> "
                  f"{SLOPE * turns:5.1f} local")
        if ceiling > 32:
            print(f"  -> the KV cache is NOT the binding constraint at C=28; raise")
            print(f"     --max-num-seqs and the harness concurrency toward {min(ceiling, 64)},")
            print(f"     then re-measure TTFT. KV can also be bought by lowering")
            print(f"     --max-model-len ({args.max_model_len:,} -> 40,960 raises the ceiling ~1.6x).")

    need_base = args.baseline_score / SLOPE
    need_10 = 10.0 / SLOPE
    secs_base = wall * 28 / (args.games * need_base)
    secs_10 = wall * 28 / (args.games * need_10)
    print(f"\nTo hold the baseline you need {need_base:.0f} turns/game "
          f"(= {secs_base:.0f} s/turn at C=28).")
    print(f"To reach 10.0 local you need {need_10:.0f} turns/game "
          f"(= {secs_10:.0f} s/turn at C=28).")
    print("\nMeasured today: ~140 s/turn, of which TTFT ~117 s (queueing). "
          "Prefix caching is already on; max-num-seqs is NOT pinned. "
          "That is where the headroom is.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

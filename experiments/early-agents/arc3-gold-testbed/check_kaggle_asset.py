"""Check whether a Kaggle Model or Dataset is a *complete* HF checkpoint.

Why: attaching an incomplete checkpoint to an offline notebook is one of the
expensive failure modes here -- the run gets through vLLM install and part of
the load before dying, burning a slice of the weekly GPU quota. This lists every
file (all pages), then asserts the invariants vLLM actually needs.

Usage:
    python check_kaggle_asset.py foysalemonshanto/qwen3-8-27b-fp8-repacked-v1/PyTorch/hf-fp8/1
    python check_kaggle_asset.py saltb0x/qwen3-8-27b-fp8 --dataset
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if not os.environ.get("KAGGLE_API_TOKEN"):
    token_path = Path(os.path.expanduser("~/.kaggle/access_token"))
    if token_path.exists():
        os.environ["KAGGLE_API_TOKEN"] = token_path.read_text().strip()
from kaggle import api  # noqa: E402

REQUIRED = ("config.json", "tokenizer.json", "tokenizer_config.json")
EXPECTED = REQUIRED + (
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
    "model.safetensors.index.json",
)


def all_files(kind: str, ref: str) -> list[dict]:
    out: list[dict] = []
    token = None
    for _ in range(60):
        if kind == "dataset":
            res = api.dataset_list_files(ref, page_token=token, page_size=200)
            key = "_dataset_files"
        else:
            res = api.model_instance_version_files(ref, page_token=token, page_size=200)
            key = "_files"
        d = vars(res)
        out.extend(d.get(key) or [])
        token = d.get("_next_page_token")
        if not token:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--dataset", action="store_true",
                    help="treat ref as owner/slug dataset instead of a 5-part model ref")
    args = ap.parse_args()

    kind = "dataset" if args.dataset else "model"
    print(f"{kind}: {args.ref}")
    files = all_files(kind, args.ref)
    if not files:
        print("  NO FILES RETURNED -- ref wrong, asset private, or API refused")
        return 2

    names, total = [], 0
    for f in files:
        d = vars(f) if not isinstance(f, dict) else f
        names.append(str(d.get("_name") or d.get("name") or "?"))
        total += int(d.get("_size") or d.get("size") or 0)
    low = {n.lower(): n for n in names}
    shards = sorted(n for n in names if n.endswith(".safetensors"))

    print(f"  files={len(names)}  bytes={total:,} ({total/1e9:.2f} GB)  shards={len(shards)}")
    missing_required = [k for k in REQUIRED if k not in low]
    missing_expected = [k for k in EXPECTED if k not in low]
    print(f"  REQUIRED missing : {missing_required or 'none'}")
    print(f"  optional missing : {[k for k in missing_expected if k not in REQUIRED] or 'none'}")

    index_present = "model.safetensors.index.json" in low
    print(f"  safetensors index: {'present' if index_present else 'ABSENT (vLLM may still glob)'}")
    if shards:
        print(f"  shards: {shards[:2]} ... {shards[-2:]}")
    print(f"  sample: {names[:8]}")
    ok = not missing_required and bool(shards)
    print(f"\n  VERDICT: {'USABLE' if ok else 'NOT USABLE'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

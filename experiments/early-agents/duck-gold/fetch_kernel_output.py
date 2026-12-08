"""Fetch a Kaggle kernel's output (log + selected files) into kernel_logs_<label>/.

Fixes the 2026-08-08 R1 process hole: a preflichted run's output sat uncollected
for 7 days because there was no fetch step. Run this after EVERY save-and-run /
submission, then record results in EXPERIMENTS.md.

Usage:
    KAGGLE_API_TOKEN=... python fetch_kernel_output.py LABEL [--kernel-user bingdongni]
        [--kernel-slug arc3-duck-gold-v1] [--include-heavy] [--timeout-s 30] [--wait]

LABEL names the output directory kernel_logs_<LABEL>/. With --wait the script
polls kernel status until complete (or error) before fetching.

Credentials: read only from the KAGGLE_API_TOKEN env var (never stored).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

API = "https://www.kaggle.com/api/v1"

# Files worth downloading by default for run analysis. Everything else
# (viewer_data, pkls) is heavy and only pulled with --include-heavy.
_DEFAULT_PATTERNS = (
    re.compile(r"benchmark\.json$"),
    re.compile(r"summary.*\.txt$"),
    re.compile(r"submission\.parquet$"),
    re.compile(r"taaf_setup_env\.json$"),
    re.compile(r"transcripts/.*\.txt$"),
    re.compile(r"interaction_log\.jsonl$"),
    re.compile(r"_score_summary|scorecard|diagnostics.*\.(json|html)$"),
)


def _headers() -> dict[str, str]:
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        raise SystemExit("KAGGLE_API_TOKEN must be set in the environment.")
    return {"Authorization": f"Bearer {token}"}


def _get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def kernel_status(user: str, slug: str) -> dict:
    raw = _get(f"{API}/kernels/status?user_name={user}&kernel_slug={slug}")
    return json.loads(raw.decode("utf-8"))


def wait_until_done(user: str, slug: str, poll_s: int = 120, max_wait_s: int = 36000) -> str:
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        status = kernel_status(user, slug)
        state = str(status.get("status", "")).lower()
        print(f"[status] {state} {status.get('failureMessage', '')}", flush=True)
        if state in {"complete", "error", "cancelacknowledged", "cancelled"}:
            return state
        time.sleep(poll_s)
    raise SystemExit("Timed out waiting for kernel to finish.")


def fetch_output(user: str, slug: str, out_dir: Path, include_heavy: bool, timeout_s: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    page_token: str | None = None
    saved, skipped = 0, 0
    while True:
        url = f"{API}/kernels/output?user_name={user}&kernel_slug={slug}"
        if page_token:
            url += f"&page_token={page_token}"
        payload = json.loads(_get(url, timeout=timeout_s).decode("utf-8"))
        if payload.get("hasLog"):
            log_text = payload.get("logNullable") or ""
            (out_dir / "run.log").write_text(log_text, encoding="utf-8", errors="replace")
            print(f"[log] saved run.log ({len(log_text)} chars)")
        for entry in payload.get("files") or []:
            file_url = entry.get("url", "")
            name = file_url.rsplit("/", 1)[-1] if file_url else ""
            if not name:
                continue
            wanted = include_heavy or any(p.search(name) for p in _DEFAULT_PATTERNS)
            if not wanted:
                skipped += 1
                continue
            target = out_dir / name.replace("..", "__")
            try:
                data = _get(file_url, timeout=timeout_s)
                target.write_bytes(data)
                saved += 1
                print(f"[file] {name} ({len(data)} bytes)")
            except Exception as exc:  # noqa: BLE001 - log and continue with other files
                print(f"[warn] failed to fetch {name}: {exc}")
        page_token = payload.get("nextPageToken") if payload.get("hasNextPageToken") else None
        if not page_token:
            break
    print(f"[done] saved={saved} skipped={skipped} -> {out_dir}")


def summarize(out_dir: Path) -> None:
    """Print the mean/median/per-game block from the log so results land in the console."""
    log = out_dir / "run.log"
    if not log.exists():
        return
    text = log.read_text(encoding="utf-8", errors="replace")
    blocks = re.findall(r"(mean score:.*?)(?=mean score:|\Z)", text, re.S)
    if blocks:
        print("\n===== FINAL SUMMARY BLOCK =====")
        print(blocks[-1].strip()[:4000])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--kernel-user", default="bingdongni")
    parser.add_argument("--kernel-slug", default="arc3-duck-gold-v1")
    parser.add_argument("--include-heavy", action="store_true")
    parser.add_argument("--timeout-s", type=int, default=60)
    parser.add_argument("--wait", action="store_true", help="Poll until the kernel finishes.")
    parser.add_argument("--poll-s", type=int, default=120)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / f"kernel_logs_{args.label}"
    if args.wait:
        state = wait_until_done(args.kernel_user, args.kernel_slug, poll_s=args.poll_s)
        if state != "complete":
            print(f"[warn] kernel final state is {state!r}; fetching whatever exists.")
    fetch_output(args.kernel_user, args.kernel_slug, out_dir, args.include_heavy, args.timeout_s)
    summarize(out_dir)


if __name__ == "__main__":
    main()

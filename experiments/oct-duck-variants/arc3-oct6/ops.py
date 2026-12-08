"""Thin, safe wrapper around the Kaggle CLI for the ARC-AGI-3 experiments.

The API token is read ONLY from the environment (KAGGLE_API_TOKEN); it is never written to disk by this script.

  python ops.py push   <variant>            push + run (always with a hard wall-clock timeout to protect the GPU quota)
  python ops.py status <variant>
  python ops.py fetch  <variant>            download only benchmark.json, serve.log and the kernel log (never the 60MB request logs)
  python ops.py submit <variant> <version> "<message>"
  python ops.py subs                        list my submissions + remaining daily allowance
"""
import json, os, subprocess, sys

COMP = "arc-prize-2026-arc-agi-3"
ROOT = r"E:/Kaggle/arc3-oct6"
OWNER = "bingdongni"
TIMEOUTS = {"smoke": 45 * 60, "bench10": 70 * 60, "full": 190 * 60}   # seconds; ~2x the expected runtime, below any runaway


def kg(*args, check=False):
    if not os.environ.get("KAGGLE_API_TOKEN"):
        sys.exit("KAGGLE_API_TOKEN is not set in the environment")
    r = subprocess.run(["kaggle", *args], text=True, capture_output=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode:
        sys.exit(out)
    return out


def vinfo(v):
    p = os.path.join(ROOT, "variants", v, "variant.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def main():
    if len(sys.argv) < 2: sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "push":
        v = sys.argv[2]; info = vinfo(v)
        prof = info.get("profile", "smoke")
        t = TIMEOUTS[prof]
        folder = os.path.join(ROOT, "variants", v)
        assert os.path.exists(os.path.join(folder, f"{v}.ipynb")), "unknown variant"
        meta = json.load(open(os.path.join(folder, "kernel-metadata.json"), encoding="utf-8"))
        assert meta["machine_shape"] == "NvidiaRtxPro6000" and meta["enable_internet"] is False, "metadata guard failed"
        print(f"pushing {v} (profile {prof}, hard timeout {t}s)")
        print(kg("kernels", "push", "-p", folder, "-t", str(t)))
    elif cmd == "status":
        print(kg("kernels", "status", f"{OWNER}/{sys.argv[2]}"))
    elif cmd == "fetch":
        v = sys.argv[2]; dest = os.path.join(ROOT, "out", v)
        os.makedirs(dest, exist_ok=True)
        print(kg("kernels", "output", f"{OWNER}/{v}", "-p", dest, "--file-pattern", r"(benchmark\.json|serve\.log)$", "--page-size", "200"))
        print("downloaded to", dest)
    elif cmd == "submit":
        v, ver, msg = sys.argv[2], sys.argv[3], sys.argv[4]
        print(kg("competitions", "submit", COMP, "-k", f"{OWNER}/{v}", "-f", "submission.parquet", "-v", ver, "-m", msg))
    elif cmd == "subs":
        print(kg("competitions", "submission-limits", COMP))
        print("\n".join(kg("competitions", "submissions", COMP).splitlines()[:8]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()

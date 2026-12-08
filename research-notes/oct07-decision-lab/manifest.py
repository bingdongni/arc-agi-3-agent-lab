"""Check evidence integrity and record the precise coverage of this research."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    rows = []
    for path in sorted((ROOT / "evidence").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        encoded = json.dumps(record["payload"], ensure_ascii=False, indent=2)
        sha = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        if sha != record["payload_sha256"]:
            raise ValueError(f"Evidence payload hash mismatch: {path.name}")
        rows.append({"file": path.name, "bytes": path.stat().st_size,
                     "source_url": record["source_url"], "retrieved_at_utc": record["retrieved_at_utc"],
                     "payload_sha256": sha})
    topics = json.loads((ROOT / "evidence/topics.json").read_text(encoding="utf-8"))["payload"]
    kernels = json.loads((ROOT / "evidence/public_kernels.json").read_text(encoding="utf-8"))["payload"]
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "verified_snapshots": len(rows),
        "evidence_bytes": sum(r["bytes"] for r in rows),
        "topic_metadata_retrieved": topics["retrieved_count"], "topic_metadata_total_at_snapshot": topics["total_count"],
        "topic_message_responses": sum(r["file"].startswith("topic_") for r in rows),
        "public_notebook_accounts_queried": len(kernels),
        "public_notebooks_listed": sum(len(k["kernels"]) for k in kernels),
        "public_notebooks_source_snapshots": sum(r["file"].startswith("code_") for r in rows),
        "scope": "Topic indexing is not reading every post. Message responses may omit pages or later replies. Account queries do not expose private solutions.",
        "sources": rows,
    }
    target = ROOT / "source_manifest.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "sources"}, ensure_ascii=True))


if __name__ == "__main__":
    main()

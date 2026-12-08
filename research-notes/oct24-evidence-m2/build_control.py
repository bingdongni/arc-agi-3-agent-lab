from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path("D:/Kaggle/arc3-evidence-m2-v1")
EXPERIMENT_NOTEBOOK = BASE_DIR / "experiment" / "arc3-evidence-m2-v1.ipynb"
EXPERIMENT_KERNEL = BASE_DIR / "experiment" / "kernel-metadata.json"
OUT_DIR = BASE_DIR / "control"
OUT_NOTEBOOK = OUT_DIR / "arc3-control-m2-v1.ipynb"
OUT_KERNEL = OUT_DIR / "kernel-metadata.json"


def main() -> None:
    notebook = json.loads(EXPERIMENT_NOTEBOOK.read_text(encoding="utf-8"))
    notebook["cells"] = [
        cell
        for cell in notebook["cells"]
        if cell.get("id") != "evidence-m2-preflight"
    ]
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if source.count("'ARC3_EVIDENCE_MEMORY': '1'") == 1:
            cell["source"] = source.replace(
                "'ARC3_EVIDENCE_MEMORY': '1'",
                "'ARC3_EVIDENCE_MEMORY': '0'",
            )
    joined = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    if "ARC3_EVIDENCE_MEMORY': '1'" in joined or "evidence-m2-preflight" in joined:
        raise RuntimeError("control still enables evidence")
    notebook["metadata"]["arc3_evidence_m2"]["arm"] = "control"
    notebook["metadata"]["arc3_evidence_m2"]["sole_variable"] = (
        "lossless evidence layer disabled"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NOTEBOOK.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    kernel = json.loads(EXPERIMENT_KERNEL.read_text(encoding="utf-8"))
    kernel.pop("id_no", None)
    kernel.update(
        {
            "id": "bingdongni/arc3-control-m2-v1",
            "title": "arc3 control m2 v1",
            "code_file": OUT_NOTEBOOK.name,
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": False,
            "machine_shape": "NvidiaRtxPro6000",
        }
    )
    OUT_KERNEL.write_text(
        json.dumps(kernel, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "notebook": str(OUT_NOTEBOOK),
                "cells": len(notebook["cells"]),
                "bytes": OUT_NOTEBOOK.stat().st_size,
                "kernel": kernel["id"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

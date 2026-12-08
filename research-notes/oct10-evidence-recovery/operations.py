"""Version-pinned Kaggle execution with hardware checks and bounded downloads."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMPETITION = "arc-prize-2026-arc-agi-3"
SLUG = "bingdongni/arc3-evidence-recovery"


def api():
    sys.path.insert(0, str(ROOT.parent / "arc3-research-20261007"))
    from collect import kaggle_api
    return kaggle_api()


def write_record(name, payload):
    record = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), "payload": payload}
    (ROOT / f"{name}.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record


def remote_kernel(a):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = SLUG.split("/")
    with a.build_kaggle_client() as client:
        return client.kernels.kernels_api_client.get_kernel(request)


def code_digest(source):
    notebook = json.loads(source)
    cells = [(c["cell_type"], "".join(c["source"]) if isinstance(c["source"], list) else c["source"])
             for c in notebook["cells"]]
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode("utf-8")).hexdigest()


def verify_remote(a, expected_version=None):
    remote = remote_kernel(a)
    metadata = remote.metadata
    if metadata.machine_shape != "NvidiaRtxPro6000" or not metadata.enable_gpu or metadata.enable_internet:
        raise RuntimeError("Platform accelerator/internet metadata does not match the submission")
    local = (ROOT / "notebook/arc3-evidence-recovery.ipynb").read_text(encoding="utf-8")
    if code_digest(local) != code_digest(remote.blob.source):
        raise RuntimeError("Platform notebook source differs from the verified local notebook")
    if expected_version is not None and metadata.current_version_number != expected_version:
        raise RuntimeError(f"Expected v{expected_version}, found v{metadata.current_version_number}")
    result = {"slug": SLUG, "version": metadata.current_version_number,
              "machine_shape": metadata.machine_shape, "enable_internet": metadata.enable_internet,
              "source_verified": True, "status": json.loads(str(a.kernels_status(SLUG)))}
    write_record("remote_verified", result)
    return result


def push(a):
    checks = json.loads((ROOT / "verification.json").read_text(encoding="utf-8"))
    if not all(checks.get(k) for k in ("real_agent_import", "prompt_hook", "real_subprocess_tool",
                                     "refresh_after_action", "real_agent_tool_dispatch")):
        raise RuntimeError("The complete local integration checks have not passed")
    current_hash = hashlib.sha256((ROOT / "evidence_memory.py").read_bytes()).hexdigest()
    if checks["runtime_hashes"]["evidence_memory.py"] != current_hash:
        raise RuntimeError("Evidence source changed after integration verification")
    # This field can affect saved execution configuration: retain the full 9-hour allowance.
    response = a.kernels_push(str(ROOT / "notebook"), timeout="32400", acc="NvidiaRtxPro6000")
    saved = response.to_dict()
    write_record("push_response", saved)
    print("PUSH", json.dumps(saved))
    print("VERIFIED", json.dumps(verify_remote(a)))


def fetch(a):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import requests
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    token = None
    downloaded = []
    while True:
        request = ApiListKernelSessionOutputRequest()
        request.user_name, request.kernel_slug = SLUG.split("/")
        a._set_paging(request, 200, token)
        with a.build_kaggle_client() as client:
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
        if response.log:
            (out / "kernel.log").write_text(response.log, encoding="utf-8")
        for item in response.files or []:
            if item.file_name not in {"benchmark.json", "serve.log", "submission.parquet", "git_status.txt"}:
                continue
            with requests.get(item.url, timeout=(10, 45), stream=True) as r:
                r.raise_for_status()
                data = bytearray()
                for chunk in r.iter_content(65536):
                    data.extend(chunk)
                    if len(data) > 8 * 1024 * 1024:
                        raise RuntimeError(f"Diagnostic file exceeds download budget: {item.file_name}")
            (out / item.file_name).write_bytes(data)
            downloaded.append({"name": item.file_name, "bytes": len(data)})
        token = response.next_page_token
        if not token:
            break
    print(json.dumps({"downloaded": downloaded, "kernel_log": (out / "kernel.log").exists()}, indent=2))


def submit(a, version):
    submitted_path = ROOT / "submitted.json"
    if submitted_path.exists():
        prior = json.loads(submitted_path.read_text(encoding="utf-8"))["payload"]
        if prior.get("version") == version:
            print("ALREADY_SUBMITTED", json.dumps(prior))
            return
    metadata = verify_remote(a, version)
    if metadata["status"].get("status") != "COMPLETE":
        raise RuntimeError("Notebook preview has not completed successfully")
    checks = json.loads((ROOT / "output_check.json").read_text(encoding="utf-8"))
    if not all(checks.get(k) for k in ("correct_gpu", "patched_runtime", "valid_parquet", "preview_actions")):
        raise RuntimeError("Actual Kaggle output checks have not passed")
    if checks.get("version") != version:
        raise RuntimeError("Output checks refer to a different notebook version")
    existing = [x.to_dict() for x in a.competition_submissions(COMPETITION, page_size=100)]
    if version == 1 and any(('/code/' + SLUG + '?') in item.get('url', '') for item in existing):
        write_record("submitted", {"version": version, "response": "Confirmed existing v1 submission"})
        print("ALREADY_SUBMITTED_CONFIRMED")
        return
    limits = a.competition_get_submission_limits(COMPETITION)
    if limits.num_allowed_now < 1:
        raise RuntimeError("No daily submission is currently available")
    response = a.competition_submit_code("submission.parquet",
        "Full-frame episodic evidence and counterexample recovery with mounted Flash-Next, retained skills and schedule-rate control.",
        COMPETITION, SLUG, version, quiet=True)
    result = response.to_dict()
    write_record("submitted", {"version": version, "response": result})
    print("SUBMITTED", json.dumps(result))
    print("SUBMISSIONS", json.dumps([x.to_dict() for x in a.competition_submissions(COMPETITION, page_size=3)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["push", "status", "fetch", "submit", "submissions"])
    parser.add_argument("--version", type=int)
    args = parser.parse_args()
    a = api()
    if args.command == "push":
        push(a)
    elif args.command == "status":
        print(json.dumps(verify_remote(a), indent=2))
    elif args.command == "fetch":
        fetch(a)
    elif args.command == "submit":
        if args.version is None:
            parser.error("submit requires --version")
        submit(a, args.version)
    else:
        limits = a.competition_get_submission_limits(COMPETITION).to_dict()
        items = [x.to_dict() for x in a.competition_submissions(COMPETITION, page_size=5)]
        print(json.dumps({"limits": limits, "submissions": items}, indent=2))


if __name__ == "__main__":
    main()

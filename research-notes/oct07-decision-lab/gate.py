"""Local evidence gate. It does not upload, submit, launch jobs or prove a medal.

PASS means recorded checks and their frozen artifacts are consistent. Reviewers
must still judge the substance of the evidence; a hash cannot validate a claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent.resolve()
RECORD = ROOT / "submission_gate.json"
STAGES = ("research_cpu", "gpu_research", "pre_upload", "pre_submit")
ALL = STAGES
GPU_AND_LATER = STAGES[1:]
UPLOAD_AND_LATER = STAGES[2:]

CRITERIA = {
    "current_source_integrity": (ALL, "Collected current-source payloads and frozen artifacts match their hashes."),
    "official_rules_review": (ALL, "Official rules and host clarifications have been reviewed."),
    "score_oracle": (ALL, "Scoring agrees with the reviewed official wheel."),
    "cpu_diagnostics": (ALL, "Exact decision and isolated installation diagnostics actually ran."),
    "notebook_static_and_clock": (ALL, "Reference Notebooks parse and use an early global budget origin."),
    "full_candidate_implementation": (GPU_AND_LATER, "Selected candidate is fully implemented and versioned."),
    "truthful_evidence_semantics": (GPU_AND_LATER, "Selected candidate does not turn heuristic misses into facts or mix attempts."),
    "full_path_module_coverage": (GPU_AND_LATER, "Module predictions, retrieval, counterexamples and recovery activate in the actual controller."),
    "independent_mechanism_roster_frozen": (GPU_AND_LATER, "Independent mechanism environments and selection protocol are frozen."),
    "bounded_gpu_research_plan": (GPU_AND_LATER, "Any GPU experiment addresses a specific uncertainty with a declared budget."),
    "asset_compliance": (GPU_AND_LATER, "Actual selected code, models, weights and external assets meet the rules."),
    "same_budget_repeated_ablation": (UPLOAD_AND_LATER, "Repeated paired comparisons support a material benefit at the same total budget."),
    "independent_generalization_evidence": (UPLOAD_AND_LATER, "Independent mechanism results support generalization; demo scores alone do not."),
    "gold_confidence_evidence": (UPLOAD_AND_LATER, "There is defensible evidence for the user's gold objective, without claiming certainty."),
    "target_config_and_offline_assets": (UPLOAD_AND_LATER, "Exact target machine and all offline mounts/configuration are frozen."),
    "long_run_110_and_cleanup": (UPLOAD_AND_LATER, "Long-run load, cold start, cancellation and output costs fit the official deadline."),
    "fresh_release_review": (UPLOAD_AND_LATER, "Rules, assets and release hashes were rechecked for this specific upload."),
    "actual_uploaded_gpu": (("pre_submit",), "Uploaded machine metadata and actual GPU logs agree with the selected target."),
    "official_submission_artifact": (("pre_submit",), "The actual official artifact is valid; a demo placeholder is insufficient."),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def artifact(path: Path) -> dict:
    resolved = path.resolve()
    if not resolved.is_relative_to(WORKSPACE):
        raise ValueError("Gate artifacts must stay in the E-drive workspace")
    return {"path": str(resolved), "sha256": digest(resolved)}


def artifact_error(ref: object) -> str | None:
    if not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or not ref["path"]:
        return "malformed artifact reference"
    expected = ref.get("sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        return "invalid artifact hash"
    try:
        path = Path(ref["path"])
        path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    except (OSError, ValueError):
        return "invalid artifact path"
    if not path.is_relative_to(WORKSPACE):
        return "artifact outside the workspace"
    if not path.is_file():
        return f"missing artifact: {path.name}"
    try:
        actual = digest(path)
    except OSError:
        return f"unreadable artifact: {path.name}"
    return None if actual == expected else f"changed artifact: {path.name}"


def evaluate(record: object, stage: str) -> dict:
    if stage not in STAGES:
        raise ValueError("Unknown gate stage")
    blockers = []
    if not isinstance(record, dict) or type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        return {"stage": stage, "ready": False, "decision": "HOLD", "blockers": ["invalid gate schema"]}
    if not isinstance(record.get("candidate_id"), str) or not record["candidate_id"].strip():
        blockers.append("missing candidate identity")
    inputs = record.get("frozen_inputs")
    if not isinstance(inputs, list) or not inputs:
        blockers.append("no frozen inputs")
    else:
        for ref in inputs:
            error = artifact_error(ref)
            if error:
                blockers.append(error)
    rows = record.get("checks")
    mapped = {}
    if not isinstance(rows, list):
        blockers.append("checks must be a list")
        rows = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] not in CRITERIA:
            blockers.append("unknown or malformed check")
            continue
        key = row["id"]
        if key in mapped:
            blockers.append(f"duplicate check: {key}")
        mapped[key] = row
        if not isinstance(row.get("status"), str) or row["status"] not in {"PASS", "FAIL", "UNVERIFIED"}:
            blockers.append(f"invalid check status: {key}")
    required = [key for key, (stages, _) in CRITERIA.items() if stage in stages]
    for key in required:
        row = mapped.get(key)
        if row is None:
            blockers.append(f"missing check: {key}")
            continue
        if row.get("status") != "PASS":
            blockers.append(f"{key}: {row.get('status', 'INVALID')}")
            continue
        evidence = row.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            blockers.append(f"no evidence for passed check: {key}")
            continue
        for ref in evidence:
            error = artifact_error(ref)
            if error:
                blockers.append(f"{key}: {error}")
    return {
        "candidate_id": record.get("candidate_id"), "stage": stage,
        "ready": not blockers, "decision": "PASS_RECORDED_CHECKS" if not blockers else "HOLD",
        "required_checks": len(required), "blockers": list(dict.fromkeys(blockers)),
        "scope": "Local recorded-evidence consistency only; no remote action, hidden-score estimate or zero-error guarantee.",
    }


def initialize() -> dict:
    if RECORD.exists():
        raise ValueError("Gate record already exists; preserve and review it instead of resetting checks")
    manifest = read_json(ROOT / "source_manifest.json")
    source_paths = []
    for row in manifest["sources"]:
        path = ROOT / "evidence" / row["file"]
        source = read_json(path)
        payload_sha = hashlib.sha256(json.dumps(source["payload"], ensure_ascii=False, indent=2).encode()).hexdigest()
        if payload_sha != row["payload_sha256"] or payload_sha != source["payload_sha256"]:
            raise ValueError("Source manifest is stale or evidence changed")
        source_paths.append(path)
    if len(source_paths) != manifest["verified_snapshots"] or not source_paths:
        raise ValueError("Invalid source coverage")
    audit = read_json(ROOT / "audit_results.json")
    probe = read_json(ROOT / "fable_probe_results.json")
    decision = read_json(ROOT / "decision_counterexamples.json")
    if audit["score_oracle"]["verified_cases"] != 512:
        raise ValueError("Expected official boundary-case scoring verification")
    if any(run["source_sha256"] != digest(Path(run["source_path"])) for run in audit["runs"]):
        raise ValueError("Recorded game audit no longer matches its inputs")
    if any(n["static_problems"] or n["sha256"] != digest(Path(n["path"])) for n in audit["notebooks"]):
        raise ValueError("Notebook audit is stale or reports definite traps")
    if (probe["notebook_sha256"] != digest(Path(probe["notebook"]))
            or probe["original_agent_sha256"] != digest(Path(probe["original_agent"]))
            or not probe["original_agent_unchanged"]):
        raise ValueError("Fable diagnostic no longer matches its input")
    if not all(probe["semantic_counterexamples"].values()):
        raise ValueError("Expected semantic counterexamples must be re-audited")
    values = decision["value_counterexample"]
    if (values["irrelevant_query_value"], values["decisive_query_value"], values["destructive_decisive_query_value"]) != ("-1/50", "2/25", "-21/50"):
        raise ValueError("Decision diagnostic is stale or differs from the reviewed exact model")

    passed = {
        "current_source_integrity": [ROOT / "source_manifest.json"],
        "official_rules_review": [ROOT / "RULES_REVIEW.md", ROOT / "BROWSER_NOTES.md"],
        "score_oracle": [ROOT / "audit_results.json"],
        "cpu_diagnostics": [ROOT / "fable_probe_results.json", ROOT / "decision_counterexamples.json"],
        "notebook_static_and_clock": [ROOT / "audit_results.json", ROOT / "clock_origin_repair.json", ROOT / "clock_cell_schema_repair.json"],
    }
    failures = {"truthful_evidence_semantics": [ROOT / "fable_probe_results.json"]}
    notes = {
        "truthful_evidence_semantics": "Reference Fable has reproduced semantic and reset-cache counterexamples; any selected implementation must address them.",
        "full_path_module_coverage": "Isolated hooks are tested, but the complete live candidate/model path is not.",
        "independent_mechanism_roster_frozen": "The protocol exists; an independent environment roster has not been implemented and frozen.",
        "gold_confidence_evidence": "No defensible numerical final-gold probability or guarantee can be inferred from current data.",
        "actual_uploaded_gpu": "Existing historical RTX logs do not validate a new upload; this turn has no new upload.",
    }
    checks = []
    for key, (_, description) in CRITERIA.items():
        evidence = passed.get(key, failures.get(key, []))
        checks.append({"id": key, "status": "PASS" if key in passed else "FAIL" if key in failures else "UNVERIFIED",
                       "description": description, "note": notes.get(key, ""),
                       "evidence": [artifact(p) for p in evidence]})
    notebooks = [Path(n["path"]) for n in audit["notebooks"]]
    paths = source_paths + notebooks + [
        ROOT / "source_manifest.json", ROOT / "audit_results.json", ROOT / "decision_counterexamples.json",
        ROOT / "fable_probe_results.json", ROOT / "clock_origin_repair.json", ROOT / "clock_cell_schema_repair.json", ROOT / "runtime_repair.json",
        ROOT / "fable_repair.json", ROOT / "collect.py", ROOT / "audit.py", ROOT / "decision_lab.py",
        ROOT / "fable_probe.py", ROOT / "manifest.py", ROOT / "gate.py", ROOT / "test_audit.py",
        ROOT / "test_decision_lab.py", ROOT / "test_gate.py", ROOT / "README.md", ROOT / "RESEARCH_REPORT.md",
        ROOT / "INNOVATION_SPEC.md", ROOT / "RULES_REVIEW.md", ROOT / "BROWSER_NOTES.md",
        ROOT / "VALIDATION_PROTOCOL.md", ROOT / "RESEARCH_CONSTRAINTS.md", Path(probe["original_agent"]),
        WORKSPACE / "arc-prize-2026-arc-agi-3/arc_agi_3_wheels/arc_agi-0.9.8-py3-none-any.whl",
        WORKSPACE / "arc3-oct6/out/base/benchmark.json",
    ]
    wheel = paths[-2]
    if digest(wheel) != audit["score_oracle"]["wheel_sha256"]:
        raise ValueError("Official wheel no longer matches scoring evidence")
    result = {"schema_version": 1, "candidate_id": "arc3-evidence-adaptation-research-v1",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "candidate_stage": "RESEARCH_SPEC_WITH_UNVALIDATED_REFERENCE_NOTEBOOKS",
              "not_uploaded": True, "no_new_gpu_job": True, "not_submitted": True,
              "frozen_inputs": [artifact(p) for p in dict.fromkeys(paths)], "checks": checks,
              "interpretation": "CPU diagnostics are complete within their scope. Generalization, full implementation and release validation remain missing. This is not a gold certificate."}
    RECORD.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true", help="Create the first record from actual current diagnostics")
    parser.add_argument("--stage", choices=STAGES, default="pre_upload")
    args = parser.parse_args()
    record = initialize() if args.init else read_json(RECORD)
    result = evaluate(record, args.stage)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    raise SystemExit(0 if result["ready"] else 2)


if __name__ == "__main__":
    main()

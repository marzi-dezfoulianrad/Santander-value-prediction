from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "reports" / "final_submission_audit.json"
MODEL_RESULTS_PATH = ROOT / "reports" / "model_results.json"
REPRODUCIBILITY_PATH = ROOT / "reports" / "reproducibility.json"
SUBMISSION_PATH = ROOT / "submissions" / "santander_value_prediction_blend.csv"
DASHBOARD_PATH = ROOT / "dashboard.html"

DASHBOARD_DATA_PATTERN = re.compile(
    r'<script id="dashboard-data" type="application/json">(.*?)</script>',
    re.DOTALL,
)


class ArtifactValidationError(RuntimeError):
    pass


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"Expected a JSON object in {path}.")
    return value


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactValidationError(message)


def validate_submission() -> dict[str, Any]:
    audit = read_json(AUDIT_PATH)
    required_fields = {
        "columns",
        "prediction_summary",
        "readback_checks_passed",
        "rows",
        "submission_bytes",
        "submission_sha256",
        "weights",
    }
    missing_fields = required_fields.difference(audit)
    require(not missing_fields, f"Audit is missing fields: {sorted(missing_fields)}")
    require(SUBMISSION_PATH.exists(), f"Missing submission: {SUBMISSION_PATH}")
    require(
        SUBMISSION_PATH.stat().st_size == audit["submission_bytes"],
        "Submission byte size does not match the audit.",
    )
    require(
        sha256_file(SUBMISSION_PATH) == audit["submission_sha256"],
        "Submission checksum does not match the audit.",
    )

    identifiers: set[str] = set()
    target_values: list[float] = []
    with SUBMISSION_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == audit["columns"], "Submission columns do not match the audit.")
        require(reader.fieldnames == ["ID", "target"], "Submission schema must be ID,target.")
        for line_number, row in enumerate(reader, start=2):
            identifier = row["ID"]
            require(bool(identifier), f"Missing ID at CSV line {line_number}.")
            require(identifier not in identifiers, f"Duplicate ID at CSV line {line_number}.")
            identifiers.add(identifier)
            try:
                target = float(row["target"])
            except (TypeError, ValueError) as exc:
                raise ArtifactValidationError(
                    f"Invalid target at CSV line {line_number}."
                ) from exc
            require(math.isfinite(target), f"Non-finite target at CSV line {line_number}.")
            require(target >= 0, f"Negative target at CSV line {line_number}.")
            target_values.append(target)

    require(len(target_values) == audit["rows"], "Submission row count does not match the audit.")
    require(bool(audit["readback_checks_passed"]), "Notebook read-back checks are not marked passed.")
    summary = audit["prediction_summary"]
    observed_summary = {
        "minimum": min(target_values),
        "maximum": max(target_values),
        "mean": sum(target_values) / len(target_values),
    }
    ordered = sorted(target_values)
    midpoint = len(ordered) // 2
    observed_summary["median"] = (
        ordered[midpoint]
        if len(ordered) % 2
        else (ordered[midpoint - 1] + ordered[midpoint]) / 2
    )
    for name, observed in observed_summary.items():
        require(
            math.isclose(observed, float(summary[name]), rel_tol=1e-12, abs_tol=1e-6),
            f"Submission {name} does not match the audit.",
        )
    require(
        math.isclose(sum(float(value) for value in audit["weights"].values()), 1.0),
        "Ensemble weights do not sum to one.",
    )
    return audit


def validate_reproducibility_manifest() -> None:
    manifest = read_json(REPRODUCIBILITY_PATH)
    require(bool(manifest.get("python")), "Reproducibility manifest is missing Python version.")
    require(bool(manifest.get("packages")), "Reproducibility manifest is missing package versions.")
    output_hashes = manifest.get("output_sha256", {})
    relative_submission_path = str(SUBMISSION_PATH.relative_to(ROOT))
    require(
        output_hashes.get(relative_submission_path) == sha256_file(SUBMISSION_PATH),
        "Reproducibility manifest has the wrong submission checksum.",
    )
    for relative_path, expected_hash in manifest.get("input_sha256", {}).items():
        input_path = ROOT / relative_path
        if input_path.exists():
            require(
                sha256_file(input_path) == expected_hash,
                f"Input checksum does not match the manifest: {relative_path}",
            )


def extract_dashboard_payload() -> dict[str, Any]:
    try:
        dashboard = DASHBOARD_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise ArtifactValidationError(f"Cannot read dashboard: {exc}") from exc
    match = DASHBOARD_DATA_PATTERN.search(dashboard)
    require(match is not None, "Dashboard does not contain its JSON payload.")
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise ArtifactValidationError(f"Dashboard contains invalid JSON: {exc}") from exc
    require(isinstance(payload, dict), "Dashboard payload must be a JSON object.")
    return payload


def validate_dashboard(audit: dict[str, Any]) -> None:
    payload = extract_dashboard_payload()
    model_report = read_json(MODEL_RESULTS_PATH)
    model_results = model_report.get("results", [])
    require(bool(model_results), "Model report contains no results.")
    require(
        math.isclose(
            float(model_results[-1]["rmse"]),
            float(audit["selected_oof_log_rmse"]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ),
        "Final model result does not match the submission audit.",
    )
    require(payload.get("audit") == audit, "Dashboard audit payload is stale.")
    require(
        payload.get("models") == model_results,
        "Dashboard model results are stale.",
    )
    customers = payload.get("submission", {}).get("customers", [])
    require(len(customers) == audit["rows"], "Dashboard customer predictions are incomplete.")


def validate_all() -> None:
    audit = validate_submission()
    validate_reproducibility_manifest()
    validate_dashboard(audit)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate committed project artifacts.")
    parser.add_argument(
        "--skip-dashboard",
        action="store_true",
        help="Validate the submission and manifests without reading dashboard.html.",
    )
    args = parser.parse_args()
    audit = validate_submission()
    validate_reproducibility_manifest()
    if not args.skip_dashboard:
        validate_dashboard(audit)
    print("Artifact validation passed.")


if __name__ == "__main__":
    main()

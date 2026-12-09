"""Run compact PINN/DPM models using the separate master GUI's JSON contract.

No GUI is imported. Arrays retain physical seconds relative to the recorded
trigger and polarity-corrected volts. The caller owns display conversion and
scoring; unavailable historical metrics/cost are never replaced with zeros.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import importlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OPERATIONS = {"measured_loocv": "PINN", "dpm_evaluate": "DPM"}
COMMON_FIELDS = {"operation", "data_dir", "shot_ids", "expected_shots", "workers", "profile_cost"}
MODEL_FIELDS = {
    "PINN": {"epochs", "hidden", "depth", "refine_current_initialization"},
    "DPM": {"calibrated"},
}


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(path, document):
    """Publish complete JSON files; brief Windows reader locks are retried."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False,
                                    default=_json_default) + "\n", encoding="utf-8")
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05)


def _positive_int(value, field):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _boolean(value, field):
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be true or false")
    return value


def _inside(root, value, field):
    path = (root / str(value)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"{field} must stay inside the package")
    return path


def validate_request(request):
    if not isinstance(request, dict):
        raise ValueError("Request must be a JSON object")
    operation = request.get("operation")
    if operation not in OPERATIONS:
        raise ValueError("operation must be measured_loocv or dpm_evaluate")
    model = OPERATIONS[operation]
    unknown = set(request) - COMMON_FIELDS - MODEL_FIELDS[model]
    if unknown:
        raise ValueError(f"Unsupported request fields: {', '.join(sorted(unknown))}")
    _positive_int(request.get("workers", 1), "workers")
    _boolean(request.get("profile_cost", False), "profile_cost")
    if "expected_shots" in request:
        _positive_int(request["expected_shots"], "expected_shots")
    if model == "PINN":
        for field, default in (("epochs", 1000), ("hidden", 8), ("depth", 8)):
            _positive_int(request.get(field, default), field)
        _boolean(request.get("refine_current_initialization", True), "refine_current_initialization")
    elif _boolean(request.get("calibrated", False), "calibrated"):
        raise ValueError("The compact DPM is fixed and unfitted; calibrated=true is unsupported")
    return model


def _shots(request, model, root, study):
    """Select complete records before the loader opens even their CSV headers."""
    metadata = root / "experimental_setup" / "experiments.csv"
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        records = list(reader)
    eligible = {}
    for record in records:
        if record.get("enabled", "").strip().lower() != "true" or record.get("diode") != "SMAJ400A":
            continue
        sid = record["shot_id"]
        if sid in eligible:
            raise ValueError(f"Duplicate experiment record: {sid}")
        eligible[sid] = record
    selected = request.get("shot_ids", sorted(eligible))
    if not isinstance(selected, list) or not selected or any(not isinstance(s, str) for s in selected):
        raise ValueError("shot_ids must be a nonempty list of complete shot IDs")
    if len(set(selected)) != len(selected):
        raise ValueError("shot_ids must not contain duplicates")
    missing = set(selected) - eligible.keys()
    if missing:
        raise ValueError(f"Shots are not enabled SMAJ400A records: {', '.join(sorted(missing))}")
    if any(re.fullmatch(r"shot[0-9]+", sid) is None for sid in selected):
        raise ValueError("Measured shot IDs must have the form shot27271")
    if request.get("expected_shots", len(selected)) != len(selected):
        raise ValueError("expected_shots does not match the selected complete-shot cohort")
    if model == "PINN" and len(selected) < 3:
        raise ValueError("Measured LOOCV needs at least three selected shots")
    data_dir = Path(request.get("data_dir", f"{model}/data")).expanduser()
    data_dir = (root / data_dir).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Input data directory is missing: {data_dir}")
    inputs = study / "inputs"
    inputs.mkdir()
    manifest = inputs / "conditions.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for sid in sorted(selected):
            writer.writerow(eligible[sid])
    loader = importlib.import_module(f"{model}.data").load_shots
    return loader(manifest, data_dir=data_dir)


def _validate_curve(path, *, bank=False):
    with np.load(path, allow_pickle=False) as saved:
        time_s = saved["time_s"]
        voltage_v = saved["voltage_v"][0] if bank else saved["voltage_v"]
        if time_s.ndim != 1 or voltage_v.shape != time_s.shape or len(time_s) < 2:
            raise ValueError(f"Invalid frozen prediction array shapes: {path}")
        if not np.isfinite(time_s).all() or not np.isfinite(voltage_v).all() or np.any(np.diff(time_s) <= 0):
            raise ValueError(f"Frozen predictions require finite values and increasing physical times: {path}")


def _run_one(model, shots, heldout_id, config, study):
    study = Path(study)
    fold = study / "folds" / heldout_id
    if model == "PINN":
        training = importlib.import_module("PINN.train")
        training.train_fold(shots, heldout_id, config, fold)
        _validate_curve(fold / "prediction.npz")
        training_shots = [shot.shot_id for shot in shots if shot.shot_id != heldout_id]
    else:
        shot = next(shot for shot in shots if shot.shot_id == heldout_id)
        prediction = importlib.import_module("DPM.model").predict(shot)
        fold.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(fold / "candidate_bank.npz",
                            time_s=prediction["time_s"],
                            voltage_v=np.asarray(prediction["voltage_v"])[None, :],
                            current_a=np.asarray(prediction["current_a"])[None, :])
        _validate_curve(fold / "candidate_bank.npz", bank=True)
        _write_json(fold / "frozen.json", {
            "status": "frozen", "model": "DPM", "shot_id": heldout_id,
            "training_shots": [], "conditions": shot.to_dict(),
            "prediction_sha256": sha256((fold / "candidate_bank.npz").read_bytes()).hexdigest(),
            "input_provenance": prediction.get("input_provenance"),
            "carrier_audit": prediction.get("carrier_audit"),
            "circuit_audit": prediction.get("circuit_audit"),
            "time_reference": "recorded_time_minus_trigger_s", "voltage_convention": "polarity_corrected",
        })
        training_shots = []
    return {"shot_id": heldout_id, "training_shots": training_shots,
            "metrics": {}, "computation_cost": None,
            "metrics_status": "Not computed by this compatibility adapter; the master GUI scores frozen arrays.",
            "cost_status": "Common-grid arithmetic profiling is unavailable in the compact adapter."}


def run_request(request, output, *, package_root=ROOT):
    model = validate_request(request)
    if not isinstance(output, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", output) is None:
        raise ValueError("output must be a new study name without directory separators")
    root = Path(package_root).resolve()
    results = _inside(root, "results", "results")
    results.mkdir(exist_ok=True)
    study = results / output
    study.mkdir(exist_ok=False)
    started = time.monotonic()
    completed, total = 0, 0
    def status(state, stage, **extra):
        _write_json(study / "status.json", dict(status=state, stage=stage, completed=completed,
                    total=total, elapsed_s=time.monotonic()-started, **extra))
    try:
        _write_json(study / "request.json", request)
        status("running", "validating_inputs")
        shots = _shots(request, model, root, study)
        total = len(shots)
        config = {
            "epochs": request.get("epochs", 1000), "threads": 1,
            "model": {"hidden": request.get("hidden", 8), "depth": request.get("depth", 8),
                      "radiation_input": "pcd"},
            "refine_current_initialization": request.get("refine_current_initialization", True),
        } if model == "PINN" else None
        workers = min(request.get("workers", 1), total)
        status("running", "training_folds" if model == "PINN" else "predicting")
        rows = []
        if workers == 1:
            for shot in shots:
                rows.append(_run_one(model, shots, shot.shot_id, config, study))
                completed += 1
                status("running", "freezing_predictions")
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_run_one, model, shots, shot.shot_id, config, study) for shot in shots]
                for future in as_completed(futures):
                    rows.append(future.result())
                    completed += 1
                    status("running", "freezing_predictions")
        rows.sort(key=lambda row: row["shot_id"])
        if model == "DPM":
            _write_json(study / "summary.json", {"rows": [dict(shot_id=row["shot_id"],
                        method="fixed_ratio_1", candidate_index=0) for row in rows]})
        result = {"status": "completed", "operation": request["operation"],
                  "study": study.relative_to(root).as_posix(), "model": model,
                  "workers_used": workers, "datasets": [{"name": "measured", "rows": rows}],
                  "time_reference": "recorded_time_minus_trigger_s",
                  "voltage_convention": "polarity_corrected",
                  "scoring_note": "Master-GUI PCD-peak windows and RMS aggregate differ from native first-event scores.",
                  "profile_cost_requested": request.get("profile_cost", False),
                  "profile_cost_status": "unavailable"}
        _write_json(study / "result.json", result)
        status("completed", "completed")
        return result
    except Exception as error:
        status("failed", "failed", error=f"{type(error).__name__}: {error}")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
        result = run_request(request, args.output)
    except Exception as error:
        print(f"Integration failed: {error}", file=sys.stderr)
        return 1
    print(result["study"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

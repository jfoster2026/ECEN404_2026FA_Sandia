"""Standalone fixed-DPM commands. Run python run.py --help."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

try:
    from .data import PACKAGE_ROOT, load_shots, load_response
    from .model import ReadoutConfig, predict, predict_conditions
except ImportError:
    from data import PACKAGE_ROOT, load_shots, load_response
    from model import ReadoutConfig, predict, predict_conditions


def _name(value):
    value = str(value)
    return value if value.startswith("shot") else "shot" + value


def _plot(path, title, prediction, reference=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axis = plt.subplots(figsize=(6, 3.6))
    if reference is not None:
        time, voltage = reference
        keep = (time >= prediction["time_s"][0]) & (time <= prediction["time_s"][-1])
        axis.plot(time[keep]*1e9, voltage[keep], label="Measured", linewidth=1)
    axis.plot(prediction["time_s"]*1e9, prediction["voltage_v"],
              label="Predicted", linewidth=1.2)
    axis.set(title=title, xlabel="Time (ns)", ylabel="Voltage (V)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _write_prediction(folder, shot_id, result):
    """Write immutable prediction and its hash before any measurement is read."""
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / "prediction.npz"
    arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
    np.savez_compressed(target, **arrays)
    record = {key: value for key, value in result.items() if key not in arrays}
    record.update(shot_id=shot_id, status="prediction_frozen_before_response_read",
                  prediction_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (folder / "prediction.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


def parser():
    root = argparse.ArgumentParser(description="Fixed DPM: carrier physics plus native circuit; no fitting")
    commands = root.add_subparsers(dest="command")
    for name, help_text in [("demo", "Predict one original shot and plot its measured comparison"),
                            ("evaluate", "Predict every enabled shot, then plot measured comparisons"),
                            ("predict", "Predict one shot or a Gaussian-input scenario; no response read")]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--conditions", type=Path, help="CSV or JSON whole-shot manifest")
        cmd.add_argument("--data-dir", type=Path, help="Override original CSV directory")
        cmd.add_argument("--shot", help="Shot ID, e.g. 27271 (demo default); evaluate defaults to all")
        cmd.add_argument("--output", type=Path, help="Fresh output directory; never overwritten")
        cmd.add_argument("--cells", type=int, default=80, help="Finite-volume cells (default 80)")
        cmd.add_argument("--step-ns", type=float, help="Maximum circuit step: PCD .25 ns, Gaussian .5 ns")
        cmd.add_argument("--area-cm2", type=float, default=10**-3.5, help="Fixed effective area, not fitted")
        if name == "predict":
            cmd.add_argument("--dose", type=float, help="Gaussian peak dose rate, rad(Si)/s")
            cmd.add_argument("--fwhm-ns", type=float, help="Gaussian radiation FWHM, ns")
            cmd.add_argument("--bias", type=float, help="Signed bias: 0 or negative reverse bias, V")
            cmd.add_argument("--load", type=float, help="Load resistance, ohms")
            cmd.add_argument("--points", type=int, default=6001)
            cmd.add_argument("--end-us", type=float, default=12.)
    return root


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    options = parser().parse_args(arguments or ["demo"])
    if not options.command:
        parser().print_help()
        return 0
    gaussian = options.command == "predict" and any(
        getattr(options, key) is not None for key in ("dose", "fwhm_ns", "bias", "load"))
    if gaussian and (options.shot or any(getattr(options, key) is None
                                        for key in ("dose", "fwhm_ns", "bias", "load"))):
        raise ValueError("A Gaussian prediction needs --dose, --fwhm-ns, --bias and --load, without --shot")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (options.output or PACKAGE_ROOT / "results" / ("dpm_" + stamp)).resolve()
    # Validate selected inputs before creating the fresh output folder.
    shots = []
    if not gaussian:
        shots = load_shots(options.conditions, options.data_dir)
        wanted = options.shot or (None if options.command == "evaluate" else "27271")
        if wanted:
            shots = [shot for shot in shots if shot.shot_id == _name(wanted)]
            if not shots:
                raise ValueError(f"Requested shot is not enabled in the conditions: {wanted}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    records = []
    if gaussian:
        result = predict_conditions(dose_rate_rad_s=options.dose,
            exposure_s=options.fwhm_ns*1e-9, bias_v=options.bias, load_ohm=options.load,
            points=options.points, end_us=options.end_us,
            step_ns=.5 if options.step_ns is None else options.step_ns,
            cells=options.cells, area_cm2=options.area_cm2)
        records.append(_write_prediction(output / "gaussian", "gaussian", result))
        _plot(output / "images" / "gaussian.png", "DPM - Gaussian input", result)
    else:
        config = ReadoutConfig(cells=options.cells, area_cm2=options.area_cm2,
                               step_ns=.25 if options.step_ns is None else options.step_ns)
        for index, shot in enumerate(shots, 1):
            print(f"Predicting {shot.shot_id} ({index}/{len(shots)})", file=sys.stderr, flush=True)
            result = predict(shot, config)
            records.append(_write_prediction(output / shot.shot_id, shot.shot_id, result))
            reference = load_response(shot) if options.command in ("demo", "evaluate") else None
            _plot(output / "images" / (shot.shot_id + ".png"), "DPM - " + shot.shot_id,
                  result, reference)
    receipt = dict(status="completed", model="fixed DPM", fitted_parameters=0,
                   prediction_count=len(records), output=str(output),
                   comparison="Original measured response, after prediction freeze" if options.command != "predict" else None,
                   scientific_scope="Forward calculation; not trained LOOCV and not an accuracy pass",
                   runs=records)
    (output / "result.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "runs"}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        raise SystemExit(str(error))

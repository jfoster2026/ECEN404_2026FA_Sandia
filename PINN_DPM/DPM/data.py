"""Whole-shot metadata, original CSV loading, and independent PCD input processing.

No diode-response value is read by load_shots, load_time_grid, or load_profile.
Both original .csv and losslessly compressed .csv.gz scope exports are accepted.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import csv
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

PACKAGE_ROOT = Path(__file__).resolve().parent

@dataclass(frozen=True)
class Shot:
    shot_id: str
    diode: str
    csv_path: Path
    time_col: str
    response_col: str
    dose_rate_rad_s: float
    exposure_s: float
    bias_v: float
    load_ohm: float
    trigger_s: float = 0.0
    polarity: float = 1.0
    trigger_verified: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)
    eligible: bool = True
    exclusion_reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "csv_path", Path(self.csv_path))
        if not self.shot_id or not self.diode:
            raise ValueError("Shot ID and diode are required")
        values = [self.dose_rate_rad_s, self.exposure_s, self.bias_v,
                  self.load_ohm, self.trigger_s, self.polarity]
        if not np.isfinite(values).all():
            raise ValueError(f"{self.shot_id}: conditions must be finite")
        if self.dose_rate_rad_s < 0 or self.exposure_s <= 0 or self.load_ohm <= 0:
            raise ValueError(f"{self.shot_id}: dose must be nonnegative; exposure and load positive")
        if self.polarity not in (-1.0, 1.0):
            raise ValueError(f"{self.shot_id}: fixed instrumentation polarity must be +1 or -1")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["csv_path"] = str(self.csv_path)
        return result


def _boolean(value, name):
    if isinstance(value, bool):
        return value
    if str(value).strip().lower() in ("true", "1", "yes"):
        return True
    if str(value).strip().lower() in ("false", "0", "no", ""):
        return False
    raise ValueError(f"{name}: expected true or false")


def load_shots(manifest=None, data_dir=None, *, diode="SMAJ400A", eligible_only=True):
    """Load complete-shot conditions from CSV or JSON, reading CSV headers only.

    CSV uses the supplied conditions.csv schema. A JSON manifest contains
    project_root and shots, using the Shot field names. Relative paths resolve
    from the manifest directory (or its JSON project_root). data_dir overrides
    only the waveform location, never conditions or trigger values. Missing
    .csv paths automatically try the identical, losslessly compressed .csv.gz.
    """
    path = Path(manifest).resolve() if manifest else PACKAGE_ROOT / "conditions.csv"
    base = path.parent
    if path.suffix.lower() == ".json":
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        base = (base / document.get("project_root", ".")).resolve()
        rows = document["shots"]
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    output, seen = [], set()
    required = ("shot_id", "csv_path", "dose_rate_rad_s", "exposure_s", "bias_v", "load_ohm")
    for original in rows:
        row = dict(original)
        missing = [key for key in required if key not in row or row[key] in (None, "")]
        if missing:
            raise ValueError(f"Conditions missing fields: {missing}")
        sid = str(row["shot_id"])
        if sid in seen:
            raise ValueError(f"Duplicate shot ID: {sid}")
        seen.add(sid)
        enabled = _boolean(row.get("eligible", row.get("enabled", True)), "enabled")
        diode_name = str(row.get("diode", "SMAJ400A"))
        if eligible_only and not enabled:
            continue
        if diode is not None and diode_name != diode:
            continue
        waveform = Path(str(row["csv_path"]))
        waveform = (Path(data_dir).resolve() / waveform.name if data_dir else base / waveform).resolve()
        if not waveform.is_file() and waveform.suffix.lower() == ".csv":
            compressed = Path(str(waveform) + ".gz")
            if compressed.is_file():
                waveform = compressed
        if not waveform.is_file():
            raise FileNotFoundError(f"{sid}: missing original waveform {waveform}")
        shot = Shot(shot_id=sid, diode=diode_name, csv_path=waveform,
                    time_col=str(row.get("time_col", "time1")),
                    response_col=str(row.get("response_col", "Diode")),
                    dose_rate_rad_s=float(row["dose_rate_rad_s"]),
                    exposure_s=float(row["exposure_s"]), bias_v=float(row["bias_v"]),
                    load_ohm=float(row["load_ohm"]), trigger_s=float(row.get("trigger_s", 0) or 0),
                    polarity=float(row.get("polarity", 1) or 1),
                    trigger_verified=_boolean(row.get("trigger_verified", False), "trigger_verified"),
                    provenance=row.get("provenance", {}) if isinstance(row.get("provenance", {}), dict) else {},
                    eligible=enabled, exclusion_reason=str(row.get("exclusion_reason", "")))
        columns = set(pd.read_csv(shot.csv_path, nrows=0).columns)
        missing = {shot.time_col, shot.response_col, "time2", "PCD3_B"} - columns
        if missing:
            raise ValueError(f"{sid}: missing columns {sorted(missing)}")
        output.append(shot)
    if not output:
        raise ValueError("No enabled shots of the requested diode type")
    return sorted(output, key=lambda shot: shot.shot_id)


def clean_aligned(time_s: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Apply one finite mask, stable time sort and duplicate-time means.

    Every aligned signal receives exactly the same finite mask and ordering.
    Means are computed jointly for duplicates after filtering, never independently
    deduplicated. Negative timestamps are retained. At least two times are required.
    """
    values = [np.asarray(time_s, dtype=np.float64)]
    values.extend(np.asarray(value, dtype=np.float64) for value in arrays)
    if any(value.ndim != 1 for value in values):
        raise ValueError("Aligned arrays must be one dimensional")
    if any(len(value) != len(values[0]) for value in values):
        raise ValueError("Aligned arrays must have equal lengths")
    keep = np.logical_and.reduce([np.isfinite(value) for value in values])
    values = [value[keep] for value in values]
    if len(values[0]) < 2:
        raise ValueError("Need at least two finite aligned time samples")
    order = np.argsort(values[0], kind="stable")
    values = [value[order] for value in values]
    unique, first, counts = np.unique(values[0], return_index=True, return_counts=True)
    if len(unique) < 2:
        raise ValueError("Need at least two distinct finite timestamps")
    result = [unique]
    result.extend(np.add.reduceat(value, first) / counts for value in values[1:])
    return tuple(result)


def _read_numeric(shot: Shot, columns: list[str]) -> list[np.ndarray]:
    try:
        frame = pd.read_csv(shot.csv_path, usecols=columns)
    except (ValueError, FileNotFoundError) as error:
        raise ValueError(f"{shot.shot_id}: cannot load requested columns {columns}: {error}") from error
    return [pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
            for column in columns]


def load_time_grid(shot: Shot) -> np.ndarray:
    """Read ONLY requested time values, independent of response NaNs or changes."""
    (time,) = _read_numeric(shot, [shot.time_col])
    return _clean_for_shot(shot, [shot.time_col], time - shot.trigger_s)[0]


def load_response(shot: Shot) -> tuple[np.ndarray, np.ndarray]:
    """Load raw voltage for training, or evaluation AFTER prediction is frozen.

    This function has no access-control magic. The LOOCV orchestrator must enforce
    the training/evaluation boundary. Raw voltage is neither polarity corrected,
    shifted, smoothed, clipped nor baseline-subtracted here.
    """
    time, voltage = _read_numeric(shot, [shot.time_col, shot.response_col])
    time, voltage = _clean_for_shot(shot, [shot.time_col, shot.response_col], time - shot.trigger_s, voltage)
    return time, voltage


def _clean_for_shot(shot: Shot, columns: list[str], *values: np.ndarray) -> tuple[np.ndarray, ...]:
    try:
        return clean_aligned(*values)
    except ValueError as error:
        lengths = [len(value) for value in values]
        finite_counts = [int(np.isfinite(value).sum()) for value in values]
        joint_count = int(np.logical_and.reduce([np.isfinite(value) for value in values]).sum())
        distinct_time_count = len(np.unique(values[0][np.isfinite(values[0])]))
        raise ValueError(
            f"{shot.shot_id}: file={shot.csv_path}, columns={columns}, input_lengths={lengths}, "
            f"finite_counts={finite_counts}, joint_finite_count={joint_count}, "
            f"distinct_finite_times={distinct_time_count}: {error}"
        ) from error


def load_profile(shot):
    """Return internal time_s, fraction, time_origin_s and input-only audit.

    Displayed time remains relative to the frozen detector 10% leading crossing.
    Retain its measured leading shoulder from one known FWHM before that anchor,
    with zero generation at the earlier endpoint. Internal solver time starts
    there: displayed_time = internal_time + time_origin_s. This is a reversible
    coordinate change, not alignment to the diode response. A fixed median is
    used only to locate the sustained 1% tail; the drive retains raw PCD samples.
    """
    detector = pd.read_csv(shot.csv_path, usecols=['time2', 'PCD3_B'])
    detector = detector.apply(pd.to_numeric, errors='coerce')
    detector = detector.replace([np.inf, -np.inf], np.nan).dropna()
    detector = detector.groupby('time2', sort=True)['PCD3_B'].mean()
    raw_time, raw_voltage = detector.index.to_numpy(), detector.to_numpy()
    if len(raw_time) < 10:
        raise ValueError('PCD profile needs at least ten finite distinct timestamps')
    count = min(len(raw_time), max(10, int(.1*len(raw_time))))
    baseline = float(np.median(raw_voltage[:count]))
    noise = float(1.4826*np.median(abs(raw_voltage[:count]-baseline)))
    time = raw_time-float(shot.trigger_s)
    positive = np.maximum(raw_voltage-baseline, 0.)
    peak = int(np.argmax(positive))
    amplitude = float(positive[peak])
    if amplitude <= max(6*noise, 1e-9):
        raise ValueError('PCD positive pulse is not resolved above its baseline noise')
    if time[0] >= 0 or time[peak] <= 0 or peak == len(time)-1:
        raise ValueError('PCD must cover pretrigger baseline, post-trigger peak and tail')
    exposure = float(shot.exposure_s)
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError('Known radiation FWHM must be positive and finite')
    origin = -exposure
    if time[0] > origin:
        raise ValueError('PCD does not cover one known FWHM before the frozen detector anchor')
    fraction = positive/amplitude
    # Detection has a declared finite search interval, not the entire noisy
    # acquisition. Reaching this cap is a failure, not a manufactured endpoint.
    step = exposure/100
    search_end = min(float(time[-1]), float(time[peak])+20*exposure)
    detection_time = np.arange(0., search_end+step/2, step)
    detection_time = detection_time[detection_time <= search_end]
    detection_signal = np.interp(detection_time, time, fraction)
    width = max(3, int(round(.05*exposure/step)) | 1)
    smooth = median_filter(detection_signal, size=width, mode='nearest')
    below = (detection_time > time[peak]) & (smooth < .01)
    hold = .5*exposure
    endpoint = None
    start = None
    for index in range(len(detection_time)):
        if not below[index]:
            start = None
        elif start is None:
            start = index
        elif detection_time[index]-detection_time[start] >= hold:
            endpoint = float(detection_time[start])
            break
    if endpoint is None:
        raise ValueError('PCD has no sustained sub-1% tail within 20 FWHM after its peak')
    # Check original resolution through the endpoint and its confirmation.
    first = max(0, int(np.searchsorted(time, origin))-1)
    last = min(len(time), int(np.searchsorted(time, endpoint+hold, side='right'))+1)
    maximum_gap = float(np.max(np.diff(time[first:last])))
    if maximum_gap > exposure/2*(1+1e-10):
        raise ValueError('PCD sample gaps exceed one half of the known FWHM')
    # Avoid artificial near-duplicate knots when adding the exact anchors.
    tolerance = exposure*1e-10
    retained = (time > origin+tolerance) & (time < endpoint-tolerance) & (abs(time) > tolerance)
    display_time = np.unique(np.r_[origin, time[retained], 0., endpoint])
    profile_fraction = np.interp(display_time, time, fraction)
    actual_start = float(profile_fraction[0])
    profile_fraction[[0, -1]] = 0.
    profile_time = display_time-origin
    leading = display_time <= 0.
    leading_integral = float(np.trapezoid(profile_fraction[leading], display_time[leading]))
    full_integral = float(np.trapezoid(profile_fraction, display_time))
    fingerprint = hashlib.sha256()
    fingerprint.update(np.ascontiguousarray(raw_time, dtype='<f8').tobytes())
    fingerprint.update(np.ascontiguousarray(raw_voltage, dtype='<f8').tobytes())
    audit = {
        'input_columns': ['time2', 'PCD3_B'], 'detector_array_sha256': fingerprint.hexdigest(),
        'baseline_v': baseline, 'noise_sigma_v': noise, 'baseline_samples': count,
        'positive_peak_v': amplitude, 'peak_time_s': float(time[peak]),
        'known_peak_dose_rate_rad_s': float(shot.dose_rate_rad_s),
        'known_fwhm_s': exposure, 'fixed_trigger_s': float(shot.trigger_s),
        'profile_end_s': endpoint, 'retained_samples': len(profile_time),
        'time_origin_s': origin, 'internal_support_end_s': float(profile_time[-1]),
        'known_detector_anchor_display_s': 0., 'internal_start_s': 0.,
        'coordinate_relation': 'display_time_s = internal_time_s + time_origin_s; no response alignment',
        'actual_start_fraction': actual_start, 'start_above_1pct_warning': bool(actual_start > .01),
        'leading_generation_integral_s': leading_integral,
        'leading_fraction_of_total_generation': leading_integral/full_integral,
        'fraction_at_trigger': float(np.interp(0., display_time, profile_fraction)),
        'maximum_input_gap_s': maximum_gap,
        'minimum_samples_per_fwhm': exposure/maximum_gap,
        'coarse_sampling_warning': bool(maximum_gap > exposure/4*(1+1e-10)),
        'sampling_rule': 'Reject gaps over FWHM/2; warn over FWHM/4. Interpolation does not restore unresolved detail.',
        'normalized_generation_integral_s': full_integral,
        'end_rule': 'First post-peak interval below 1% for 0.5 FWHM; endpoint at interval start',
        'end_detection_only': 'Linear resampling at FWHM/100; median width 0.05 FWHM',
        'end_search_limit': '20 FWHM after detector peak; no endpoint means rejection',
        'drive': 'Original positive baseline-subtracted PCD samples / positive PCD peak; PWL interpolation',
        'boundary_truncation': 'Retain independent leading shoulder from one FWHM before frozen 10% anchor; force that endpoint to zero; sub-1% late tail set to zero',
        'assumptions': 'PCD voltage proportional to dose rate; reported peak dose calibrates peak; detector bandwidth, saturation and relative propagation delay unverified',
        'diode_response_read': False, 'response_selected_shift_s': 0.,
    }
    return {'time_s': profile_time, 'fraction': profile_fraction, 'time_origin_s': origin, 'audit': audit}

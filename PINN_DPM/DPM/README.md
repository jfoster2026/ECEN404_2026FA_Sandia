# Deterministic Physics Model (DPM)

Calculates the radiation-induced voltage waveform of an SMAJ400A diode from known conditions and an independent radiation input. It solves the carrier equations directly and then drives the native diode circuit. **It does not train on measured voltages.** This folder contains the model, original measurements, 200 synthetic datasets and simple comparisons; it has no GUI or web application.

![Fixed-model prediction for shot 27271](examples/shot27271.png)

*Shot 27271 is a fixed forward calculation using its conditions and PCD trace. Its measured diode voltage is opened only after prediction. All 21 comparisons are in `examples/`.*

## Results (fixed model, 21 shots)

The same fixed model is evaluated for all 21 measured shots. There are no fitted training folds. NRMSE is RMSE divided by the measured voltage range in the scored interval; the average is the arithmetic mean of the 21 per-shot errors.

| Window | Average NRMSE | Median NRMSE | Range | Shots under 10 % |
|---|---|---|---|---|
| First response: 20 completed pulses and one 200 ns step interval | **50.19 %** | 46.02 % | 13.33-78.28 % | 0 / 21 |

A completed first pulse includes its first recovery; only missing recovery permits the initial 200 ns fallback. The comparison plots show -0.2 to 1 microsecond, not the scored interval. The fixed model misses substantial amplitude, ringing and recovery behavior. Numerical implementation checks do not establish experimental accuracy.

Saved examples use 80 carrier cells, effective area 0.00031622776601683794 cm2 and a maximum circuit step of 0.125 ns. New recorded-PCD commands retain the original default of 0.25 ns; pass `--step-ns 0.125` to use the saved example's setting. The master GUI applies its own windows, peak normalization and root-mean-square error aggregation, so its scores differ from this saved table.

## How it works

**Inputs:** dose rate in rad(Si)/s, signed bias voltage, load resistance, radiation duration and the independent PCD trace. A separate synthetic mode accepts a declared Gaussian radiation pulse from four scalar conditions.

1. **Radiation to carriers.** The independent pulse produces excess carriers through the assumed silicon generation law. Measured diode voltage is not an input.
2. **Solve the carrier equation.** A conservative finite-volume discretization and SciPy BDF solver advance diffusion, drift and Shockley-Read-Hall/Auger recombination.
3. **Collect current.** Prompt collection and delayed boundary flux produce current using a fixed effective area and prompt/delayed ratio of one.
4. **Solve the circuit.** The native diode circuit converts the current into terminal voltage using the fixed bias and load. No external simulator is needed.
5. **Freeze, then compare.** The predicted arrays and their hash are saved before measured voltage is read for a comparison plot.

The numerical equations were extracted from the existing project. Checks against the original implementation reproduce carrier and voltage arrays exactly; changing a held-out response does not change the prediction.

## Run it

Use **Python 3.12**. From this `DPM/` folder, with your Python environment active:

```bash
python -m pip install -r requirements.txt

python run.py                              # one measured-shot demonstration, shot 27271
python run.py demo --shot 27283             # another measured comparison
python run.py evaluate --step-ns 0.125      # all 21 fixed-model comparisons
python run.py predict --shot 27283          # independent PCD prediction; no diode-response read
python run.py predict --dose 5e10 --bias=-5.25 --load 81.3 --fwhm-ns 41
                                           # declared Gaussian input, not a measured PCD trace
```

The last command generates **one new synthetic waveform** using the same Gaussian-input DPM approach as the 200 included synthetic datasets. It saves prediction arrays (`.npz`), metadata and a plot.

A one-shot demonstration took about four seconds on the development machine; runtime depends on the input and computer. Each run prints its fresh output directory under `results/`, containing predicted arrays, provenance and a simple plot. Existing run directories are never overwritten. Use `--output results/my_run` to name a new output directory.

**Use your own datasets:**

Copy `conditions.csv` and add one row per complete SMAJ400A shot. Supply its original CSV path, dose rate, radiation duration, signed bias, load, time/response channel names, independent trigger time and fixed instrumentation polarity. The normal scope columns are `time1`, `Diode`, `time2` and `PCD3_B`. Keep seconds for time and duration; represent reverse bias as a negative voltage. Do not derive alignment, polarity or scaling from the diode waveform being predicted.

```bash
python run.py evaluate --conditions my_conditions.csv --data-dir my_data
python run.py predict --conditions my_conditions.csv --data-dir my_data --shot 90001
```

Relative metadata and data-directory paths are resolved from the terminal's current directory. Relative `csv_path` values are resolved from the metadata file's folder; `--data-dir` instead points directly to the CSV directory and uses each filename. Remove or disable rows you are not supplying (`enabled=false`). An explicit relative `--output` is resolved from your current directory; without it, outputs go under `DPM/results/`.

Change numerical settings explicitly with `--cells`, `--step-ns` or `--area-cm2`. Changing effective area changes a physical assumption; choosing it against held-out response errors would turn the fixed-model comparison into fitted calibration.

**The 200 synthetic datasets:**

`synthetic/waveforms/` contains the original 200 generated CSVs, unchanged. `synthetic/index.csv` lists their conditions and split assignments; `synthetic/manifest.json` records generator settings. There are 100 Gaussian-input families, each with 81.3-ohm and 1-megohm siblings. Keep both siblings together in any training/test split. These are hypothetical simulations, not 200 measured experiments.

The pool uses 80 cells, circuit steps capped at 0.5 ns through 1 microsecond and 5 ns afterward, and 6,001 saved points through 12 microseconds. Its Gaussian input differs from the recorded-PCD examples. The `predict` command with four scalar conditions runs that Gaussian-input model; it does not claim to reproduce an arbitrary experimental PCD trace.

**Use with the master GUI:**

Keep `PINN_DPM/` beside the repository's `master_gui/` folder. Create `PINN_DPM/.venv` and install the package requirements as described in the [package setup guide](../README.md#download-and-run), then follow the [GUI setup guide](../../master_gui/README_MASTERGUI.md) and choose **DPM**. The GUI discovers the sibling package and its Windows or POSIX environment; its metadata already points to the bundled original CSVs. The older `master_gui/pinn_dpm/` layout is also supported.

The small package `handoff/` adapter returns native predictions; the GUI handles its own display and scoring. For a new GUI test, add it to the GUI test library and add an enabled matching numeric shot ID to `PINN_DPM/experimental_setup/experiments.csv`; changes to `DPM/conditions.csv` alone do not register a GUI shot. No GUI code is included in this model folder. Cost profiling is unavailable in this minimal adapter.

## Files

| File | Contents |
|---|---|
| `model.py` | Carrier-equation solver, fixed current collection and measured/Gaussian prediction functions |
| `circuit.py` | Native diode circuit |
| `data.py` | Conditions, original scope loading and independent PCD processing |
| `run.py` | Standalone demonstration, evaluation and prediction commands |
| `conditions.csv` | Editable metadata for the 21 measured shots |
| `data/` | The 21 original Sandia CSVs, unchanged |
| `synthetic/` | The 200 original synthetic CSVs, index and generator manifest |
| `examples/` | 21 simple saved fixed-model comparison images |
| `3Diodes.lib` | Circuit-library parameters |
| `requirements.txt` | Tested Python dependency versions |

Measured data occupy about 408 MB; synthetic data occupy about 59 MB. The 160 MB `data_27277.csv` uses Git LFS: run `git lfs pull` after cloning. All other original waveform files are ordinary CSVs. See the [package README](../README.md#download-and-run) for complete download instructions.

## Limitations

- The DPM is a fixed assumed model, not a model fitted to the measured cohort and not a neural network.
- Effective area, geometry, lifetimes and field approximations are assumptions. Agreement with a numerical solver is not proof that they describe the physical device completely.
- Recorded-PCD predictions cover the declared prompt horizon; the GUI leaves unsupported later times unavailable rather than extrapolating them.
- Synthetic accuracy measures agreement with the assumed generator. It does not establish accuracy on new measured devices or pulses.

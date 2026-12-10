# Physics-Informed Neural Network (PINN)

Predicts the radiation-induced voltage waveform of an SMAJ400A diode from its test conditions and independently measured radiation pulse. The model was developed with **21 measured Sandia shots**. This folder contains the model, training commands, original measurements and a small saved example; it has no GUI or web application.

![Held-out prediction for shot 27271](examples/shot27271.png)

*Shot 27271 was excluded during training. The example model was fitted to the other 20 complete shots for 1,000 updates. All 21 saved comparisons are in `examples/`.*

## Results (leave-one-out, 21 shots)

Each shot was predicted by a fresh model trained on the other 20. These saved results use eight hidden layers of eight neurons, 1,000 Adam updates, voltage-loss weight 100 and ADE-loss weight 0.1. NRMSE is RMSE divided by the measured voltage range in the scored interval. The average is the arithmetic mean of the 21 per-shot errors.

| Window | Average NRMSE | Median NRMSE | Range | Shots under 10 % |
|---|---|---|---|---|
| First response: 20 completed pulses and one 200 ns step interval | **26.82 %** | 26.24 % | 6.29-59.37 % | 1 / 21 |

A completed first pulse includes its first recovery. Only the shot without completed recovery uses 200 ns from its reference onset. The plots show -0.2 to 1 microsecond for comparison; this display interval is not the scored interval. The model captures some prompt responses but misses substantial ringing, amplitude and recovery behavior. These results do not establish convergence or accuracy on new experiments.

New standalone runs report full-record NRMSE and R-squared when prediction support covers the reference. The separate master GUI uses its own windows, peak normalization and root-mean-square aggregation. Those scores are not interchangeable with the saved first-response table above.

## How it works

**Inputs:** dose rate in rad(Si)/s, signed diode bias in volts, load resistance in ohms, radiation duration in seconds, requested timestamps and the independent PCD radiation trace.

1. **Whole-shot training.** A complete experimental shot is excluded. Input normalization and effective collection area are fitted using only the remaining shots.
2. **Carrier network.** A small neural network represents excess-carrier density through the diode depth and time. Positive carrier construction and initial/boundary conditions remain part of the model.
3. **Physics residual.** The nonlinear ambipolar diffusion equation accounts for diffusion, drift, Shockley-Read-Hall recombination and Auger recombination. Its residual supplies the physics loss.
4. **Current to voltage.** Prompt and delayed carrier collection produce a current. A differentiable native diode circuit converts it into voltage; measured training-voltage error flows backward through the circuit to the network.
5. **Freeze, then compare.** The checkpoint, preprocessing, predicted current/voltage and circuit identity are saved before the excluded diode voltage is opened for scoring or plotting. Negative timestamps are retained; predictions are never shifted to a measured peak.

This is the existing project model extracted into a small package. The carrier equations and native circuit were checked against the original implementation; the supplied example reproduces its saved prediction exactly. No external circuit simulator is required.

## Run it

Use **Python 3.12**. From this `PINN/` folder, with your Python environment active:

```bash
python -m pip install -r requirements.txt

python run.py demo                         # replay the supplied held-out model and plot shot 27271
python run.py loocv --shot 27283 --neurons 4 --layers 1 --updates 1
                                           # quick fresh-training execution check, not an accuracy result
python run.py loocv                         # train and compare all 21 whole-shot holdouts
python run.py train-all --output my_model   # fit all enabled shots for later predictions; not LOOCV
```

The saved demo needs no retraining. A full 21-fold, 1,000-update run can take hours on a CPU. The one-update command checks execution only. Each command prints its output directory; new outputs go under `results/` and existing run directories are never overwritten. `loocv` creates one simple measured/predicted PNG per completed fold.

**Change the PINN settings:**

```bash
python run.py configure --neurons 8 --layers 8 --updates 1000
python run.py configure --learning-rate 0.001 --physics-weight 0.1 --samples 128 --pde-points 32
python run.py configure --show
```

`neurons` is the width of each hidden layer; `layers` counts hidden layers; `updates` is the fixed Adam-update budget per fitted model. Settings are saved in `results/settings.json` for future standalone runs. Flags on a training command override the saved settings for that run. Model selection must use training shots only; do not tune settings against an excluded response and call it untouched validation.

**Use your own datasets:**

1. Copy `conditions.csv` to a new metadata file and add one row per complete shot. Keep one diode type in the cohort and give each shot a unique `shot_id`, such as `shot90001`.
2. Point `csv_path` to each original scope CSV. Supply `dose_rate_rad_s`, `exposure_s`, `bias_v`, `load_ohm`, `time_col`, `response_col`, `trigger_s` and `polarity`. Reverse bias is negative, for example -5.25 V. Times and duration are seconds. `trigger_s` must come from independent trigger/PCD information, never the diode response.
3. Keep the scope's diode channel (normally `Diode`) and independent detector channels `time2` and `PCD3_B`. `time_col` is normally `time1`. Preserve raw voltage values and negative physical timestamps. An alternative input-only prediction can omit response values; the normal metadata loader expects the response column header.
4. Train on the enabled rows, or predict a new shot with an existing checkpoint:

```bash
python run.py loocv --metadata my_conditions.csv --data-dir my_data --updates 1000
python run.py train-all --metadata training_conditions.csv --data-dir my_data --output my_model
python run.py predict --checkpoint results/my_model/checkpoint.pt --metadata new_conditions.csv --data-dir new_data --shot 90001
```

Relative metadata, data-directory and checkpoint paths are resolved from the terminal's current directory. Relative `csv_path` values are resolved from the metadata file's folder; `--data-dir` instead points directly to the CSV directory and uses each filename. Remove or disable rows you are not supplying (`enabled=false`). A relative `--output my_model` always goes under this model's `results/my_model/`.

A prediction reads known inputs, requested times and PCD, not the new shot's diode voltage. The shipped checkpoint excludes only shot 27271; predictions for its training shots are labeled in-sample. A model fitted by `train-all` is for inference and is not a held-out validation result.

**Use with the master GUI:**

Keep the repository's `PINN_DPM/` and `master_gui/` folders beside each other:

```text
ECEN404_2026FA_Sandia/
    master_gui/
        smaj_gui.py
        smaj_models.py
        siamese_ridge_metadata.csv
    PINN_DPM/
        .venv/
        PINN/
        DPM/
        handoff/
        experimental_setup/
        PACKAGE_MANIFEST.json
```

From `PINN_DPM/` on Windows, create the model environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The GUI discovers `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on Linux/WSL/macOS inside `PINN_DPM/`. See the [package setup guide](../README.md#download-and-run) for both platforms. The GUI was developed and tested on Windows; the older `master_gui/pinn_dpm/` package layout remains supported.

Run the GUI from its own folder/environment using [its setup guide](../../master_gui/README_MASTERGUI.md). The bundled GUI metadata already points to the originals under `PINN_DPM/PINN/data/`. Choose **PINN**, then **Model selected test** or **Run all tests**. The GUI stages its selected original CSVs; the adapter selects the corresponding metadata and returns frozen native predictions for the GUI to score. For a new GUI dataset, add the test in the GUI's test library **and** add an enabled matching row to `PINN_DPM/experimental_setup/experiments.csv`. Use numeric shot IDs such as `shot90001`, the staged CSV basename, an independently established trigger and signed negative reverse bias. Editing `PINN/conditions.csv` alone does not register a GUI shot.

Close and reopen the GUI after adding or editing data/conditions, then select the tests again. If you edit model source code, close the GUI and rename `PINN_DPM/gui_jobs` to a fresh archive name before rerunning so an older model cache is not reused.

The supplied GUI currently requests 8 neurons, 8 layers and 1,000 updates itself; standalone `configure` settings do not override that explicit request. To change GUI training settings, change its PINN request's `hidden`, `depth` and `epochs` fields in `smaj_models.py` before starting a new run. The compact adapter does not profile computation cost; unavailable cost remains unavailable.

## Files

| File | Contents |
|---|---|
| `model.py` | Neural carrier field, physical constants, independent radiation representation and ADE residual |
| `train.py` | Training, whole-shot splits, frozen checkpoints and inference |
| `circuit.py` | Native differentiable diode circuit and training-only current initialization |
| `data.py` | Original CSV loading, shot conditions, independent PCD processing and time loading/cleaning |
| `run.py` | Standalone demo, training, prediction and settings commands |
| `conditions.csv` | Editable conditions and file paths for the 21 shots |
| `data/` | The 21 original Sandia CSVs, unchanged |
| `examples/` | 21 saved comparison images and one small held-out inference checkpoint |
| `3Diodes.lib` | Circuit-library parameters used by the native circuit |
| `requirements.txt` | Tested Python dependency versions |

The originals occupy about 408 MB in this folder. `data_27277.csv` uses Git LFS because it exceeds GitHub's ordinary file limit; run `git lfs pull` from the repository root after cloning. A missing LFS object is a short text pointer, not a usable waveform. See the [package README](../README.md#download-and-run) for download/setup steps.

## Limitations

- Only 21 development shots from one diode type. New independent experiments are needed to establish performance beyond this cohort.
- Collection area, depth, lifetime, equilibrium density and field approximations are model assumptions, not individually measured device properties.
- The model requires independent radiation input. Four scalar conditions alone do not recreate an arbitrary measured PCD waveform.
- The native circuit omits cable reflections and some measurement-network details. A reasonable-looking waveform does not prove complete device physics.
- The 200 synthetic datasets are shipped only with the DPM. They are simulated responses, not additional measured experiments.

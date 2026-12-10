# SMAJ400A Master GUI

The master GUI is a desktop app that predicts the voltage waveform of an SMAJ400A diode during a
radiation pulse and compares the prediction with the measured waveform. It
includes five models (Siamese, KAN, PINN, DPM and Tabular) and scores them with
the same comparison windows. The data-driven models predict each held-out test
using the other tests; the DPM calculates its waveform from fixed physics without
training. Predictions are then compared with measurements.

**The master GUI runs from `smaj_gui.py`.** Start it with `python smaj_gui.py`
(full steps below).

The GUI files are in this `master_gui/` folder. The PINN/DPM package and original
waveforms are included beside it in `PINN_DPM/`. Run `cd master_gui` first and
follow the steps below from inside it.

## Files

| File | What it is |
| --- | --- |
| `smaj_gui.py` | The GUI. Run this file. |
| `smaj_models.py` | The models and the scoring code. Must be in the same folder as `smaj_gui.py`. |
| `siamese_ridge_metadata.csv` | The 21 tests: dose rate, bias, load, PCD width, scope scale factor and the path to each waveform file. |

## 1. Install Python and the packages

You need **Python 3.12** (Tkinter is included with the python.org installer).
In PowerShell, from the folder that holds the three files:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "numpy>=2.0,<3" "pandas>=2.2,<4" "scipy>=1.12,<2" "matplotlib>=3.8,<4" "torch>=2.5,<3" "pykan==0.2.8" "scikit-learn>=1.3,<2" "tqdm>=4.66,<5" "pyyaml>=6,<7"
```

On macOS or Linux, use `python3.12 -m venv .venv` and `.venv/bin/python`
instead. The GUI was developed and tested on Windows.

## 2. Use the included waveform data and model package

The 21 original Sandia waveforms are included in `../PINN_DPM/PINN/data/`, and
`siamese_ridge_metadata.csv` already points to them. They total about 408 MB;
the largest file uses Git LFS. Install [Git LFS](https://git-lfs.com/) and run
these commands from this checkout to fetch the original file contents:

```bash
git lfs install
git lfs pull
```

```text
repository/
    master_gui/
        smaj_gui.py
        smaj_models.py
        siamese_ridge_metadata.csv
    PINN_DPM/
        PINN/data/data_27271.csv
        PINN/data/...
        DPM/
        requirements.txt
```

The filenames are `data_27271.csv` through `data_27289.csv`, plus
`data_27306.csv` and `data_27307.csv`. Each scope export contains the `Diode`
and `PCD3_B` channels. If you use files elsewhere, change `waveform_csv` in
`siamese_ridge_metadata.csv`; relative paths are resolved from this GUI folder.

Create the separate PINN/DPM environment once, from `master_gui/`:

```powershell
py -3.12 -m venv ..\PINN_DPM\.venv
..\PINN_DPM\.venv\Scripts\python.exe -m pip install -r ..\PINN_DPM\requirements.txt
```

On macOS or Linux, use `python3.12 -m venv ../PINN_DPM/.venv`, then
`../PINN_DPM/.venv/bin/python -m pip install -r ../PINN_DPM/requirements.txt`.
The GUI discovers this sibling package and either environment layout
automatically. See the [PINN/DPM guide](../PINN_DPM/README.md) for standalone
commands and model settings.

## 3. Run the GUI

The GUI starts from `smaj_gui.py`. From the same folder:

```powershell
.\.venv\Scripts\python.exe smaj_gui.py
```

## Using the GUI

1. Pick a model with the **Model: Siamese | KAN | PINN | DPM | Tabular** buttons
   at the top.
2. Choose a test from the list on the left, then click **Model selected test**.
   The plot shows the measured waveform (solid) and the prediction (dashed). The
   cards above the plot give the error (NRMSE, %) and R².
3. Use **First 200 ns | Prompt window | Full waveform** to change the time range.
   **View waveform stats** shows the full statistics for that test.
4. **Run all tests** predicts every test with the current model and shows a
   table of results, with a **Download CSV** button. From that window,
   **Input sensitivity** plots the error against dose rate and PCD width.
5. **Compare models** runs every model and opens a side-by-side comparison:
   summary statistics, per-test results, sensitivity plots, and every model's
   prediction for one test on the same plot.
6. **Choose tests…** lets you leave tests out of any model, or add new tests
   (drop the scope CSV into a `new_tests` folder and enter its conditions).
   For PINN/DPM, also add the matching enabled shot and physical conditions to
   `../PINN_DPM/experimental_setup/experiments.csv`.

## The five models

| Model | How it predicts | Requirements and runtime |
| --- | --- | --- |
| **Siamese** | Kernel ridge regression that maps a test's conditions (dose rate, bias, load, PCD width) to its waveform. | Yes, a few seconds per test. |
| **KAN** | A Kolmogorov-Arnold network that predicts the voltage at each time from the measured PCD3_B dose-rate signal, bias and load. | Yes. The first run trains one network per held-out test (a few minutes each) and saves them in `.smaj_gui/kan_networks/`; later runs reuse them. |
| **PINN** | A physics-informed neural network driving a diode-circuit model. | Uses the included `../PINN_DPM/` package and its own Python environment. A full 21-test run can take hours. |
| **DPM** | A deterministic physics model of the diode circuit; not fitted to any test. | Uses the included `../PINN_DPM/` package and its environment; no training step. |
| **Tabular** | Google's pretrained TabFM model, given sample points from the other tests as examples. | No. Needs the team's `tabfm_handoff/` package, its environment and the 6 GB model weights (non-commercial license). |

The PINN and DPM use the sibling `../PINN_DPM/` package. An earlier standalone
layout with `pinn_dpm/` beside `smaj_gui.py` is also supported. Tabular still
needs its separate `tabfm_handoff/` package beside `smaj_gui.py`; follow that
package's setup instructions. Missing optional packages do not prevent Siamese
and KAN from running.

For an uncached PINN request, **Model selected test** can first train every
selected LOOCV fold before displaying the chosen test. Completed results are
cached for later use.

## Troubleshooting

- **"CSV not found"**: check the `waveform_csv` path in
  `siamese_ridge_metadata.csv` and run `git lfs pull` to fetch the bundled data.
- **"No module named …"**: run the GUI with the environment's Python
  (`.\.venv\Scripts\python.exe`), not the system `python`.
- **KAN is slow the first time**: it is training its networks. Copy a
  `.smaj_gui/kan_networks/` folder from a computer that already has them to
  skip this.
- Running `python smaj_models.py` directly only prints a reminder to start the
  GUI with `smaj_gui.py`; it is used that way when the Tabular model runs.

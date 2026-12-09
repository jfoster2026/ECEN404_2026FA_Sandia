# PINN and DPM

Two independent SMAJ400A radiation-response models: the PINN (Physics Informed Neural Network) and DPM (Deterministic Physics Model). Both include the original sponsor-provided Sandia CSVs and example comparison plots. The PINN also includes one trained example checkpoint, and the DPM includes 200 synthetic datasets.

- [PINN setup and commands](PINN/README.md): neural carrier model, whole-shot training, saved demo and configurable neurons/layers/updates.
- [DPM setup and commands](DPM/README.md): fixed carrier/circuit solver, recorded-PCD predictions and Gaussian synthetic scenarios.

## Download and run

Install Git and [Git LFS](https://git-lfs.com/) first. One original CSV is 160 MB, so Git LFS is needed to fetch its contents intact. Do not rely on GitHub's Download ZIP to include LFS data; the default archive can contain only pointers.

```bash
git lfs install
git clone --single-branch --branch main https://github.com/jfoster2026/ECEN404_2026FA_Sandia.git
cd ECEN404_2026FA_Sandia
git lfs pull
cd PINN_DPM
```
**To run the models independently**, open PowerShell or a terminal in VSCode inside the downloaded `PINN_DPM` folder. Run the following setup and model commands from that folder. Set up its Python environment once. Use Python 3.12.

On Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe PINN/run.py demo
.\.venv\Scripts\python.exe DPM/run.py demo
```

On Linux/WSL/macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python PINN/run.py demo
.venv/bin/python DPM/run.py demo
```

For the remaining examples, use `.\.venv\Scripts\python.exe` on Windows and `.venv/bin/python` on Linux/WSL/macOS; the arguments after the interpreter are the same. Replace `<number>` with the numeric shot ID you want to run.

The PINN demo loads the trained example model to check that prediction works. For new PINN training, use the commands below or the [PINN guide](PINN/README.md). The DPM calculates its response directly without training.

When running the above commands:

| Command | What happens |
|---|---|
| PINN demo | Loads the already-trained example checkpoint, predicts shot 27271, and plots it against the measurement. No retraining. |
| DPM demo | Calculates shot 27271 directly from the physics equations, then plots it against the measurement. The DPM has no training step. |

This is to get a quick demo of the pre-trained model, which will plot shot27271 by default.

For any other shot's display, use the command:

```bash
.venv/bin/python PINN/run.py demo --shot <number>
```
For example, for shot 27283, use:
```bash
.venv/bin/python PINN/run.py demo --shot 27283
```

The command prints where it saved the prediction and plot. Outputs go into the model’s `results/` folder. Under the demo command, no training occurs and saves a comparison plot using the selected checkpoint.

The bundled `PINN/examples/model.pt` was trained on the other 20 shots while excluding shot 27271. Its comparison for shot 27283 is in-sample because shot 27283 was used during training; run `loocv --shot 27283` for a fresh held-out comparison. Each of the 21 saved example plots came from its own held-out model, but only the shot 27271 checkpoint is bundled.

**An additional note:** Some paths shown in this README do not exist immediately after downloading the project. The setup command creates `.venv/`, while model runs automatically create their output directories, such as `PINN/results/`, `DPM/results/`, and run-specific `images/` or `folds/` folders when applicable. Training commands also create the corresponding checkpoint files.

You do not need to create these output folders manually. The master-GUI application is included in the repository's separate `master_gui/` folder; its setup is described below.

For **new PINN training and evaluation**, run:

```powershell
.\.venv\Scripts\python.exe PINN/run.py loocv --neurons 8 --layers 8 --updates 1000
```

This sets up a PINN with 8 neurons, 8 layers, and 1000 updates, before performing the following process 21 times for the supplied dataset:

1. Sets aside one complete shot.
2. Train a fresh PINN using the other 20 shots.
3. Saves its prediction before reading the excluded shot’s measured voltage.
4. Compare the prediction with that measurement and save a plot.

The counts of 21 shots and 20 training shots refer to the supplied dataset. Adding enabled shots changes these counts; LOOCV always holds out one complete shot and trains on the others.

For just training and evaluating one model, use:
```bash
.venv/bin/python PINN/run.py loocv --shot <number>
```

This trains a fresh model on the other 20 shots, then predicts shot `<number>` and saves its held-out comparison plot, and only on shot `<number>`.

For **running and evaluating the DPM**:

To calculate the shot `<number>`, compare the results to measurements, and save a comparison plot:

```bash
.venv/bin/python DPM/run.py demo --shot 27283
```

To calculate all shots and save the same results and comparison plots:

```bash
.venv/bin/python DPM/run.py evaluate
```

To calculate shot 27283 without reading its measured diode response and save a prediction-only plot:

```bash
.venv/bin/python DPM/run.py predict --shot 27283
```

All DPM commands run without training and save their plots under the run’s `images/` folder in `DPM/results/`.

Comparison plots are saved in `PINN/results/<run_name>/images/` or `DPM/results/<run_name>/images/`. They do not open automatically; open the PNG files manually.

To train **one model using all 21 shots for future predictions**, use:

```powershell
.\.venv\Scripts\python.exe PINN/run.py train-all --output my_model
```

That creates `PINN/results/my_model/checkpoint.pt`. This file is a singular trained model on the data, without any loocv validation.

You can save different settings for future standalone training:

```powershell
.\.venv\Scripts\python.exe PINN/run.py configure --neurons 16 --layers 3 --updates 500
```
This example sets the defaults for future standalone `loocv` and `train-all` runs to 16 neurons, 3 layers, and 500 updates, unless you override them with command-line flags. It does not change existing checkpoints.

To add **new datasets to the model**, do the following:

1. Add the new data csv file to `PINN/data/` or `DPM/data/`.
2. Add an enabled row to `PINN/conditions.csv` or `DPM/conditions.csv`, including its filename, shot ID, dose rate, pulse duration, bias, load, independent trigger time and polarity.
3. For the PINN, run `loocv` or `train-all`. For the DPM, run `demo --shot <number>` or `evaluate`.

The assumption for the PINN/DPM is that the CSV must contain the expected time, diode-voltage and independent PCD channels. Keep the datasets within the same SMAJ400A diode type. For the integration with the master GUI, instructions are further down below.

Use a unique, unused shot number when adding a dataset to the conditions CSV. For example, `90001` is an example ID for your own dataset, not an included shot. After you add its row and data file, `--shot 90001` selects the row whose `shot_id` is `shot90001` in your conditions CSV.

## Run through the master GUI

The repository includes the [master GUI and its setup guide](../master_gui/README_MASTERGUI.md). Keep the downloaded folders in this layout:

```text
ECEN404_2026FA_Sandia/
    master_gui/
        .venv/                  # GUI's Python environment
        smaj_gui.py
        smaj_models.py
        README_MASTERGUI.md
        siamese_ridge_metadata.csv
    PINN_DPM/
        .venv/                  # PINN/DPM Python environment
        PINN/
        DPM/
        handoff/
        experimental_setup/
        PACKAGE_MANIFEST.json
```

Create the model environment inside `PINN_DPM/` using the setup commands above. The GUI finds the sibling `PINN_DPM/` package and its `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on Linux/WSL/macOS. The GUI was developed and tested on Windows. The older layout with `master_gui/pinn_dpm/` is also supported.

### Configure the GUI's data paths

The included `master_gui/siamese_ridge_metadata.csv` already points to the bundled original CSVs. For example, its `waveform_csv` entry for shot 27271 is relative to `master_gui/`:

```text
../PINN_DPM/PINN/data/data_27271.csv
```

No manual data copy is needed for this layout. If you move the data or add a new test, update its `waveform_csv` entry to the actual CSV path.

### Start the GUI

Install the GUI's own dependencies using [its setup guide](../master_gui/README_MASTERGUI.md), then launch `smaj_gui.py` with its environment's Python.

For a Windows GUI environment named `.venv`, run this from `master_gui/`:

```powershell
.\.venv\Scripts\python.exe smaj_gui.py
```

The execution path is:

```text
Click a GUI button
    → smaj_models.py prepares the request
    → handoff/integration.py launches the appropriate model
    → the model saves its predictions
    → the GUI reads them and displays comparisons
```

Choose **PINN** or **DPM**, then:

- **Model selected test:** displays the chosen test's result; when results are uncached, the GUI may first calculate the entire selected cohort, including all selected PINN LOOCV folds.
- **Run all tests:** displays results across the selected cohort.
- Completed results can be reused from the GUI's cache.

Selecting one test for display does not necessarily limit the first calculation to one test, so the first PINN request can require a full training run.

The GUI calls the adapter directly; it does **not** run `run.py`. Keep `handoff/`, `experimental_setup/experiments.csv` and `PACKAGE_MANIFEST.json` for compatibility.

### GUI settings and new datasets

The supplied GUI explicitly requests **8 neurons, 8 layers and 1,000 updates** for the PINN. The standalone `configure` command does not override those explicit GUI settings.

For new GUI datasets:

1. Add the test to the GUI's test library and provide its original CSV path.
2. Add an enabled matching row to `PINN_DPM/experimental_setup/experiments.csv`, using a numeric shot ID such as `shot90001` and the corresponding physical conditions.
3. Close and reopen the GUI, then select the updated cohort.

Editing `PINN/conditions.csv` or `DPM/conditions.csv` alone does not register a new GUI shot; it must also be added to `PINN_DPM/experimental_setup/experiments.csv`.

The GUI computes its displayed errors using its own evaluation windows and normalization. Those values should not be treated as interchangeable with differently defined standalone or historical metrics.

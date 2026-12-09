# PINN and DPM

Two independent SMAJ400A radiation-response models, with the original Sandia CSVs, 21 simple comparison images per model, one small PINN example checkpoint and the DPM's 200 synthetic datasets. No GUI, web app, training archive or environment is included.

- [PINN setup and commands](PINN/README.md): neural carrier model, whole-shot training, saved demo and configurable neurons/layers/updates.
- [DPM setup and commands](DPM/README.md): fixed carrier/circuit solver, recorded-PCD predictions and Gaussian synthetic scenarios.

The working files total about **0.88 GB** before Python dependencies. Most space is the two requested copies of the 408 MB original measured dataset. The synthetic CSVs add 59 MB. Model source, documentation and demonstrations occupy only a few megabytes.

## Download and run

Install Git and [Git LFS](https://git-lfs.com/) first. One original CSV is 160 MB, so Git LFS is needed to fetch its contents intact. Do not rely on GitHub's Download ZIP to include LFS data; the default archive can contain only pointers.

```bash
git lfs install
git clone --single-branch --branch PINN/DPM https://github.com/jfoster2026/ECEN404_2026FA_Sandia.git pinn_dpm
cd pinn_dpm
git lfs pull
```

Use Python 3.12. On Windows:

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

The PINN demonstration replays an existing held-out checkpoint. Fresh training and all settings are documented in its README. The DPM performs a new fixed forward calculation. Neither command starts a GUI.

## Master GUI

Place this complete folder, named `pinn_dpm`, beside the separately supplied `smaj_gui.py` and `smaj_models.py`. The Windows environment path above matches that GUI's discovery rule. `handoff/integration.py` implements its existing subprocess contract; `experimental_setup/experiments.csv` supplies its metadata lookup. The GUI's own original-data folder and dependencies remain managed by its README. Both models also run independently, as shown above.

`PACKAGE_MANIFEST.json` binds the shipped files and data hashes. Original measured and synthetic CSV bytes are preserved. Demonstrations are saved scientific evidence, not a guarantee of predictive accuracy on new data. New outputs are stored under `results/` and are ignored by Git.

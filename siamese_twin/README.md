# Siamese Twin Waveform Model

Predicts how an SMAJ400A diode responds to a pulse of ionizing radiation: the full voltage waveform, from four test conditions. It was built for a senior capstone project with only **21 measured shots**, so the model is designed for very small datasets.

![Held-out prediction for shot 27283](example_prediction.png)

*Shot 27283 was never seen during training. The model was fit on the other 20 shots.*

## Results (leave-one-out, 21 shots)

Each shot is predicted by a model trained on the other 20. The error is RMSE normalized by the measured peak (NRMSE). The average is the root-mean-square of the 21 per-shot errors, so the worst shots count more than in a plain mean. It is the same "Average" the GUI shows.

| Window | Average NRMSE | Median NRMSE | Range | Shots under 10 % |
|---|---|---|---|---|
| First 200 ns | 9.06 % | 7.42 % | 1.22–16.83 % | 15 / 21 |
| Prompt window (−60 to 1000 ns) | **6.84 %** | 5.57 % | 0.92–13.58 % | 17 / 21 |
| Full waveform (to 5 µs) | 17.52 % | 10.61 % | 2.93–38.47 % | 9 / 21 |

The project goal was an average under 10 % on the prompt window, and the model meets it at 6.84 %.

The full-window error is higher because the tail knots are coarse. The ringing after about 1 µs gets smoothed into its average level, as the example plot shows.

## How it works

**Inputs:** dose rate (log scale), bias voltage, load resistance and PCD pulse width, plus a few interaction terms.

1. **Waveform → knots.** Each measured waveform is lightly smoothed and sampled at fixed times. The knots are 10 ns apart through the prompt pulse and coarser in the tail.
2. **Siamese twins.** Every pair of training shots is a "twin". The model learns how the knot voltages *change* when the conditions change, fitting `g(xᵢ) − g(xⱼ) ≈ yᵢ − yⱼ` over all 20 × 19 = 380 ordered pairs.
3. **Kernel ridge regression.** Ridge regression on pair differences is algebraically identical to centered kernel ridge regression: `Σᵢ≠ⱼ (rᵢ − rⱼ)² = 2N Σᵢ (rᵢ − r̄)²`. So the pairs are never built explicitly. A prediction is the training-mean waveform plus a similarity-weighted sum of each shot's deviation from that mean.
4. **Training-only model selection.** Ten kernels (linear, RBF, and RBF plus linear "hybrid"/"regime" terms) and four ridge penalties are scored with exact closed-form leave-one-out (PRESS) residuals on the training shots only. The held-out shot never influences the choice.
5. **PCHIP reconstruction.** Predicted knots are joined with monotone cubic Hermite interpolation, so the curve passes through every knot without overshooting.

The pairwise idea follows twin neural network regression (Wetzel et al., 2022) and pairwise difference regression (Tynes et al., 2021). Ridge regression is from Hoerl & Kennard (1970) and its kernel form from Saunders et al. (1998); PCHIP is from Fritsch & Carlson (1980).

## Run it

```bash
pip install -r requirements.txt

python siamese_twin_gui.py                    # desktop GUI
python siamese_twin.py                        # leave-one-out table for all 21 shots
python siamese_twin.py --shot 27283           # one held-out shot, with a plot
python siamese_twin.py --predict 5e10 5.25 81.3 41   # dose rate, bias V, load Ω, PCD width ns
```

Leave-one-out over all 21 shots takes under 10 seconds.

**GUI:**
- **Model selected test:** hold out a shot, predict it, and compare.
- **Run all tests:** leave-one-out table, downloadable as CSV.
- **Predict waveform:** enter new conditions. The model trains on all 21 shots and draws the nearest measured test for reference.
- **Window toggle:** First 200 ns, Prompt window and Full waveform views.

## Files

| File | Contents |
|---|---|
| `siamese_twin.py` | The model: data loading, kernels, ridge solve, model selection, prediction, scoring and the command-line interface |
| `siamese_twin_gui.py` | Tkinter desktop GUI |
| `smaj400a_waveforms.csv` | 21 measured waveforms, aligned to the PCD peak, scope-calibrated and resampled to a 2 ns grid. The test conditions are listed in `siamese_twin.py`. |

## Limitations

- 21 shots from one diode type. These are development-validation results; new independent shots are needed to confirm accuracy on future tests.
- The pairs reuse the same 21 measurements, so they are not 380 independent samples.
- Conditions far outside the measured range (dose rate 1e10–6e11 rad/s; bias 0 or 5.25 V; load 50 Ω, 81.3 Ω or 1 MΩ) are extrapolation.

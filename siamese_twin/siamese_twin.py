"""Siamese twin (kernel ridge) model for SMAJ400A diode radiation waveforms.

Predicts a diode's full voltage waveform from four test conditions (dose rate,
bias voltage, load resistance and PCD pulse width) using 21 measured shots.

How it works
------------
1. Each measured waveform is sampled at fixed time "knots" (10 ns apart across
   the prompt pulse, coarser in the tail), after light Gaussian smoothing.
2. Every pair of training shots is a "twin": the model learns how the knot
   voltages change when the conditions change, g(x_i) - g(x_j) ~ y_i - y_j.
   Ordered-pair ridge regression reduces exactly to centered kernel ridge
   regression, so the pairs never need to be built explicitly.
3. The kernel and ridge penalty are chosen by inner leave-one-out validation on
   the training shots only (closed-form PRESS residuals), so the held-out shot
   never influences model selection.
4. The predicted knots are joined with monotone cubic (PCHIP) interpolation.

Usage
-----
    python siamese_twin.py                 # leave-one-out results for every shot
    python siamese_twin.py --shot 27288    # one held-out shot, with a plot
    python siamese_twin.py --predict 5e10 5.25 81.3 41   # new conditions
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE/'smaj400a_waveforms.csv'

# Test conditions for the 21 SMAJ400A shots. Waveforms (aligned to the PCD peak,
# scope-calibrated, resampled to a 2 ns grid) are in smaj400a_waveforms.csv.
CONDITIONS = pd.DataFrame([
    # shot_id, dose_rate (rad/s), bias_v, load_ohm, pcd_fwhm_ns
    (27271, 1.28e10, 0.00, 1e6, 40.8), (27272, 1.28e10, 0.00, 81.3, 41.2),
    (27273, 1.25e10, 5.25, 81.3, 38.9), (27274, 1.19e10, 5.25, 1e6, 41.9),
    (27275, 1.10e10, 5.25, 81.3, 43.7), (27276, 1.40e10, 0.00, 81.3, 39.7),
    (27277, 1.06e10, 0.00, 81.3, 41.1), (27278, 1.16e10, 0.00, 81.3, 45.3),
    (27279, 6.22e10, 0.00, 81.3, 41.6), (27280, 5.63e10, 0.00, 1e6, 44.4),
    (27281, 6.25e10, 0.00, 1e6, 44.5), (27282, 6.41e10, 0.00, 1e6, 42.9),
    (27283, 8.11e10, 0.00, 1e6, 38.5), (27284, 5.11e10, 5.25, 81.3, 43.9),
    (27285, 4.86e10, 5.25, 1e6, 41.3), (27286, 4.74e11, 0.00, 81.3, 41.2),
    (27287, 6.25e11, 0.00, 1e6, 44.3), (27288, 6.02e11, 5.25, 81.3, 41.1),
    (27289, 5.59e11, 5.25, 1e6, 41.2), (27306, 1.15e10, 0.00, 50.0, 43.6),
    (27307, 5.09e11, 0.00, 50.0, 38.4),
], columns=['shot_id', 'dose_rate', 'bias_v', 'load_ohm', 'pcd_fwhm_ns'])

# Fixed knot times (ns): dense across the prompt pulse, coarse in the tail.
KNOTS_NS = np.unique(np.r_[
    -150, -100, -75, np.arange(-60, 81, 5), 100, 125, 150, 180, 220, 270, 330,
    400, 500, 650, 800, 1000, 1250, 1600, 2000, 2500, 3200, 4000, 5000,
    np.arange(-60, 1001, 10)]).astype(float)
PROMPT_KNOTS = (KNOTS_NS >= -60) & (KNOTS_NS <= 1000)

KERNELS = ('linear', 'rbf:0.5', 'rbf:1.0', 'rbf:2.0', 'hybrid:0.5', 'hybrid:1.0',
           'hybrid:2.0', 'regime:0.5', 'regime:1.0', 'regime:2.0')
ALPHAS = (0.01, 0.1, 1.0, 10.0)

# Scoring windows (ns). "full" uses every measured sample.
WINDOWS = {'early': (-60, 140), 'prompt': (-60, 1000), 'full': (-np.inf, np.inf)}
WINDOW_LABELS = {'early': 'First 200 ns', 'prompt': 'Prompt window', 'full': 'Full waveform'}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(path=DATA_CSV):
    """Return (conditions, waveforms) where waveforms maps shot_id -> DataFrame."""
    table = pd.read_csv(path)
    time = table.time_ns.to_numpy(float)
    waves = {int(shot): pd.DataFrame({'time_ns': time, 'actual_v': table[str(shot)].to_numpy(float)})
             for shot in CONDITIONS.shot_id}
    return CONDITIONS.copy(), waves


def knot_voltages(wave):
    """Lightly smooth the measured waveform and sample it at the knots."""
    good = wave.actual_v.notna().to_numpy()
    time, voltage = wave.time_ns.to_numpy()[good], wave.actual_v.to_numpy()[good]
    smooth = gaussian_filter1d(voltage, 0.75)
    return np.interp(KNOTS_NS, time, smooth, left=np.nan, right=np.nan)


# ----------------------------------------------------------------------------
# Kernel ridge regression on twin (pair) differences
# ----------------------------------------------------------------------------
def encode(conditions):
    """Fixed unit scaling (no fitting on held-out data) plus interaction terms."""
    dose = np.log10(conditions.dose_rate.to_numpy(float)/1e10)
    bias = conditions.bias_v.to_numpy(float)/5.25
    high = (conditions.load_ohm.to_numpy(float) >= 1e5).astype(float)
    low = (1-high)*(conditions.load_ohm.to_numpy(float)/81.3-1)
    width = conditions.pcd_fwhm_ns.to_numpy(float)/40-1
    return np.column_stack([dose, bias, high, low, width,
                            dose*bias, dose*high, bias*high, dose*low])


def kernel(left, right, kind):
    """Similarity between two sets of test conditions."""
    x, y = encode(left), encode(right)
    if kind == 'linear':
        return 1 + 2*(x@y.T)
    name, length = kind.split(':')
    weights = np.array([1, 2, 1.5, 2, 2], float)
    distance = np.sum(((x[:, None, :5]-y[None, :, :5])*weights)**2, axis=2)
    similarity = np.exp(-distance/(2*float(length)**2))
    if name == 'hybrid':
        features = [0, 1, 2, 3, 5, 6, 7, 8]
        similarity += x[:, features]@y[:, features].T
    elif name == 'regime':
        features = [1, 2, 3, 7]
        similarity += x[:, features]@y[:, features].T
    return similarity


def _solve(K, targets, alpha):
    """Centered kernel ridge per group of knots that share the same shots.

    Ordered-pair regression on y_i - y_j is identical to centered ridge
    (sum_{i!=j}(r_i - r_j)^2 = 2N sum_i (r_i - mean r)^2). Returns the fitted
    groups and exact leave-one-out (PRESS) residuals for model selection.
    """
    valid = np.isfinite(targets)
    patterns = {}
    for column in range(targets.shape[1]):
        patterns.setdefault(valid[:, column].tobytes(), []).append(column)
    groups, loo = [], np.full_like(targets, np.nan)
    for columns in patterns.values():
        rows = np.flatnonzero(valid[:, columns[0]])
        values = targets[np.ix_(rows, columns)]
        k = K[np.ix_(rows, rows)]
        column_mean, grand_mean = k.mean(axis=0), float(k.mean())
        centered = k-column_mean[None, :]-column_mean[:, None]+grand_mean
        mean = values.mean(axis=0)
        inverse = np.linalg.inv(centered+alpha*np.eye(len(rows)))
        coefficient = inverse@(values-mean)
        hat = centered@inverse + 1/len(rows)
        if len(rows) > 1:
            fitted = centered@coefficient+mean
            loo[np.ix_(rows, columns)] = (values-fitted)/np.maximum(1-np.diag(hat)[:, None], 1e-10)
        groups.append(dict(columns=columns, rows=rows, column_mean=column_mean,
                           grand_mean=grand_mean, mean=mean, coefficient=coefficient))
    return groups, loo


def fit(conditions, targets):
    """Choose kernel and penalty by inner leave-one-out RMSE on the prompt knots."""
    if len(conditions) < 3:
        raise ValueError('Need at least three training shots.')
    times = KNOTS_NS[PROMPT_KNOTS]
    weights = np.diff(np.r_[times[0], (times[:-1]+times[1:])/2, times[-1]])
    best = None
    for kind in KERNELS:
        K = kernel(conditions, conditions, kind)
        for alpha in ALPHAS:
            groups, loo = _solve(K, targets, alpha)
            errors = loo[:, PROMPT_KNOTS]
            covered = (np.isfinite(errors)*weights).sum(axis=1)
            rmse = np.sqrt(np.nansum(errors**2*weights, axis=1)/np.maximum(covered, 1e-12))
            score = rmse[covered > 0].mean()
            if best is None or score < best['inner_loo_rmse_v']:
                best = dict(kernel=kind, alpha=alpha, groups=groups, inner_loo_rmse_v=score)
    best['conditions'] = conditions.reset_index(drop=True).copy()
    return best


def predict_knots(model, conditions):
    """Knot voltages for new conditions: training mean + kernel-weighted differences."""
    K = kernel(conditions, model['conditions'], model['kernel'])
    out = np.empty((len(conditions), len(KNOTS_NS)))
    for group in model['groups']:
        k = K[:, group['rows']]
        centered = k-group['column_mean'][None, :]-k.mean(axis=1)[:, None]+group['grand_mean']
        out[:, group['columns']] = centered@group['coefficient']+group['mean']
    return out


def reconstruct(time, knots):
    """Join the knot voltages with a monotone cubic (PCHIP) curve."""
    curve = PchipInterpolator(KNOTS_NS, knots, extrapolate=False)
    return curve(np.clip(time, KNOTS_NS[0], KNOTS_NS[-1]))


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def score_window(time, actual, predicted, window):
    """RMSE normalized by the measured peak (baseline-relative) in the window, plus R²."""
    start, end = WINDOWS[window]
    valid = np.isfinite(actual) & np.isfinite(predicted) & (time >= start) & (time <= end)
    pre = np.isfinite(actual) & (time >= -150) & (time < -60)
    if valid.sum() < 5 or pre.sum() < 3:
        return dict(nrmse_pct=np.nan, r2=np.nan, peak_error_pct=np.nan)
    residual = actual[valid]-predicted[valid]
    baseline = np.median(actual[pre])
    pred_pre = np.isfinite(predicted) & (time >= -150) & (time < -60)
    pred_baseline = np.median(predicted[pred_pre]) if pred_pre.sum() >= 3 else baseline
    peak = np.max(np.abs(actual[valid]-baseline))
    pred_peak = np.max(np.abs(predicted[valid]-pred_baseline))
    sst = np.sum((actual[valid]-actual[valid].mean())**2)
    return dict(nrmse_pct=100*np.sqrt(np.mean(residual**2))/peak,
                r2=1-np.sum(residual**2)/sst if sst > 1e-15 else np.nan,
                peak_error_pct=100*abs(pred_peak-peak)/peak)


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
class SiameseTwin:
    """Loads the data once and runs held-out or new-condition predictions."""

    def __init__(self, path=DATA_CSV):
        self.conditions, self.waves = load_data(path)
        self.knots = {shot: knot_voltages(wave) for shot, wave in self.waves.items()}

    def _targets(self, conditions):
        return np.vstack([self.knots[int(shot)] for shot in conditions.shot_id])

    def held_out(self, shot_id):
        """Train on every other shot, predict this one, and score it."""
        shot_id = int(shot_id)
        if shot_id not in self.waves:
            raise ValueError(f'Unknown shot {shot_id}.')
        train = self.conditions[self.conditions.shot_id != shot_id].reset_index(drop=True)
        test = self.conditions[self.conditions.shot_id == shot_id]
        model = fit(train, self._targets(train))
        wave = self.waves[shot_id]
        time, actual = wave.time_ns.to_numpy(), wave.actual_v.to_numpy()
        predicted = reconstruct(time, predict_knots(model, test)[0])
        scores = {window: score_window(time, actual, predicted, window) for window in WINDOWS}
        return dict(shot_id=shot_id, time=time, actual=actual, predicted=predicted,
                    scores=scores, kernel=model['kernel'], alpha=model['alpha'],
                    training_shots=train.shot_id.tolist(),
                    conditions=test.iloc[0].to_dict())

    def predict_new(self, dose_rate, bias_v, load_ohm, pcd_fwhm_ns, time=None):
        """Train on all shots and predict a waveform for new conditions."""
        query = pd.DataFrame([dict(shot_id=0, dose_rate=dose_rate, bias_v=bias_v,
                                   load_ohm=load_ohm, pcd_fwhm_ns=pcd_fwhm_ns)])
        model = fit(self.conditions, self._targets(self.conditions))
        time = np.arange(-150.0, 5000.1, 2.0) if time is None else time
        return dict(time=time, predicted=reconstruct(time, predict_knots(model, query)[0]),
                    kernel=model['kernel'], alpha=model['alpha'], conditions=query.iloc[0].to_dict())

    def leave_one_out(self, progress=None):
        """Hold out each shot in turn. Returns one row of scores per shot."""
        rows = []
        for index, shot in enumerate(self.conditions.shot_id, 1):
            if progress:
                progress(f'Shot {shot} ({index}/{len(self.conditions)})')
            result = self.held_out(shot)
            row = dict(shot_id=shot, kernel=result['kernel'], alpha=result['alpha'])
            for window, score in result['scores'].items():
                row.update({f'{window}_{key}': value for key, value in score.items()})
            rows.append(row)
        return pd.DataFrame(rows)


def plot_result(result, path=None):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    for axis, window in zip(axes, ('prompt', 'full')):
        axis.plot(result['time'], result['actual'], color='#426b9a', label='Measured')
        axis.plot(result['time'], result['predicted'], '--', color='#d26828', label='Siamese prediction')
        if window == 'prompt':
            axis.set_xlim(*WINDOWS['prompt'])
        score = result['scores'][window]
        axis.set_title(f"{WINDOW_LABELS[window]} | NRMSE {score['nrmse_pct']:.2f}% | R² {score['r2']:.3f}")
        axis.set_xlabel('Time (ns)')
        axis.set_ylabel('Diode output (V)')
        axis.grid(alpha=.25)
        axis.legend(loc='upper right')
    figure.suptitle(f"Shot {result['shot_id']} held out | kernel {result['kernel']}, alpha {result['alpha']:g}")
    if path:
        figure.savefig(path, dpi=150)
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Siamese twin waveform model (SMAJ400A).')
    parser.add_argument('--shot', type=int, help='hold out and plot one shot')
    parser.add_argument('--save', help='save the plot to this PNG instead of showing it')
    parser.add_argument('--predict', nargs=4, type=float,
                        metavar=('DOSE_RATE', 'BIAS_V', 'LOAD_OHM', 'PCD_FWHM_NS'),
                        help='predict a waveform for new conditions and write it to CSV')
    args = parser.parse_args()
    model = SiameseTwin()
    if args.shot:
        result = model.held_out(args.shot)
        for window, score in result['scores'].items():
            print(f"{WINDOW_LABELS[window]:>14}: NRMSE {score['nrmse_pct']:6.2f}%   R^2 {score['r2']:7.3f}")
        plot_result(result, args.save)
    elif args.predict:
        result = model.predict_new(*args.predict)
        out = HERE/'predicted_waveform.csv'
        pd.DataFrame(dict(time_ns=result['time'], predicted_v=result['predicted'])).to_csv(out, index=False)
        print(f"Kernel {result['kernel']}, alpha {result['alpha']:g}. Saved {out.name}.")
    else:
        table = model.leave_one_out(progress=lambda text: print(text, end='\r'))
        print(' '*40, end='\r')
        columns = ['shot_id', 'early_nrmse_pct', 'prompt_nrmse_pct', 'full_nrmse_pct', 'prompt_r2', 'kernel']
        print(table[columns].round(3).to_string(index=False))
        print('\nAverage (RMS) NRMSE (%):  first 200 ns {:.2f} | prompt {:.2f} | full {:.2f}'.format(
            *(np.sqrt(np.mean(table[f'{w}_nrmse_pct']**2)) for w in WINDOWS)))


if __name__ == '__main__':
    main()

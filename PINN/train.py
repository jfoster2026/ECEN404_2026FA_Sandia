"""Whole-shot training and frozen native inference; no GUI or external simulator."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import platform
import random
import sys
import time
import numpy as np
import torch
if __package__:
    from .model import ModelConfig, RadiationPINN, RadiationProfile
    from .circuit import (CircuitConfig, SMAJ400ACircuit, make_batches,
        initialize_current, voltage_loss, circuit_from_checkpoint)
    from .data import Shot, load_time_grid, load_response, load_profile
else:
    from model import ModelConfig, RadiationPINN, RadiationProfile
    from circuit import (CircuitConfig, SMAJ400ACircuit, make_batches,
        initialize_current, voltage_loss, circuit_from_checkpoint)
    from data import Shot, load_time_grid, load_response, load_profile
ROOT = Path(__file__).resolve().parent
FEATURE_NAMES = ['log10_dose_rate_rad_s','log10_exposure_s','bias_v','log10_load_ohm']

"""Training-only condition-matched, dose-scaled waveform baseline."""
import numpy as np


# The baseline is a deliberately simple benchmark: it stores training waveforms
# as current-per-dose templates at normalized pulse phase. It is fit per fold.
def fit_baseline(shots, responses, *, max_points=2048):
    templates = []
    for shot, (time_s, voltage_v) in zip(shots, responses):
        indices=select_time_indices(time_s,shot.exposure_s,max_points)
        time_s,voltage_v=time_s[indices],voltage_v[indices]
        templates.append({
            "shot_id": shot.shot_id, "load_ohm":shot.load_ohm,"bias_v":shot.bias_v,
            "phase": (time_s / shot.exposure_s).tolist(),
            "current_per_dose": (shot.polarity * voltage_v / shot.load_ohm / shot.dose_rate_rad_s).tolist(),
        })
    return {"name": "nearest_load_bias_training_mean_current_per_dose_at_equal_pulse_phase", "templates": templates,
            "outside_training_support": "zero", "pretrigger": "exact_zero"}


# Known load and bias choose the nearest training condition. No held-out waveform
# similarity is used, so this comparison remains a legitimate training-only baseline.
def predict_baseline(state, time_s, *, dose_rate_rad_s, exposure_s, load_ohm, bias_v):
    t = np.asarray(time_s, dtype=float)
    if dose_rate_rad_s < 0 or exposure_s <= 0:
        raise ValueError("Baseline requires dose >= 0 and exposure > 0")
    # Exact circuit-condition matches are preferred; ties use equal weights.
    # This distance is fixed from known conditions, never response similarity.
    distances=np.asarray([(np.log10(v['load_ohm']/load_ohm))**2+((v['bias_v']-bias_v)/5.25)**2 for v in state['templates']])
    if not len(distances): raise ValueError('Baseline needs at least one training shot')
    chosen=[v for v,d in zip(state['templates'],distances) if abs(d-float(distances.min()))<1e-12]
    # Interpolation changes only the time grid; outside a training template's
    # support the baseline returns zero rather than extrapolating a pulse.
    values = [np.interp(t / exposure_s, v['phase'], v['current_per_dose'], left=0., right=0.) for v in chosen]
    if not values:
        raise ValueError("Baseline needs at least one training shot")
    pred = np.mean(values, axis=0) * dose_rate_rad_s
    return np.where(t <= 0, 0., pred)

"""Deterministic bounded time-grid selection using known inputs only."""

import numpy as np


def _nearest_indices(time_s: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if not len(targets):
        return np.empty(0, dtype=np.int64)
    right = np.searchsorted(time_s, targets, side="left")
    right = np.clip(right, 0, len(time_s) - 1)
    left = np.maximum(right - 1, 0)
    # A tie chooses the earlier time; no platform-dependent sorting decisions.
    choose_left = np.abs(targets - time_s[left]) <= np.abs(time_s[right] - targets)
    return np.where(choose_left, left, right).astype(np.int64)


# This policy spends a bounded sample budget across the record, the pulse window,
# and the positive-time tail. It is chosen from time and exposure, never from peaks.
def select_time_indices(time_s: np.ndarray, exposure_s: float,
                        max_points: int = 4096) -> np.ndarray:
    """Select <=max_points sorted indices, retaining the full support endpoints.

    Half the budget spans original sample indices uniformly. One quarter samples
    physical time linearly in [-exposure, 5*exposure], clipped to recorded support.
    The remainder samples a logarithmic positive tail from exposure to the last
    recorded time. Targets map to their nearest available recorded timestamps.
    Duplicate choices are collapsed; missing event/tail support is not fabricated.

    This is a fixed resource policy, not fitted preprocessing. It accepts no
    response values. The caller can interpolate frozen predictions back onto all
    original evaluation times; training templates can use the same policy with
    a separately documented smaller budget.
    """
    time = np.asarray(time_s, dtype=np.float64)
    if time.ndim != 1 or len(time) < 2:
        raise ValueError("time_s must be one dimensional with at least two samples")
    if not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
        raise ValueError("time_s must contain finite, strictly increasing unique times")
    if isinstance(max_points, (bool, np.bool_)) or not isinstance(max_points, (int, np.integer)) or max_points < 2:
        raise ValueError("max_points must be an integer >= 2 to retain both endpoints")
    if not np.isfinite(exposure_s) or exposure_s <= 0:
        raise ValueError("exposure_s must be finite and positive")
    if len(time) <= max_points:
        return np.arange(len(time), dtype=np.int64)

    uniform_budget = max(2, max_points // 2)
    event_budget = max_points // 4
    tail_budget = max_points - uniform_budget - event_budget
    uniform = np.rint(np.linspace(0, len(time) - 1, uniform_budget)).astype(np.int64)

    event_lo = max(time[0], -float(exposure_s))
    event_hi = min(time[-1], 5.0 * float(exposure_s))
    if event_budget and event_lo <= event_hi:
        targets = np.linspace(event_lo, event_hi, event_budget)
        # Include trigger and irradiation end when budget allows, inside the
        # allocated event budget. Their nearest samples may legitimately coincide.
        if event_budget >= 4:
            for known_time in (0.0, float(exposure_s)):
                if event_lo <= known_time <= event_hi:
                    targets[np.argmin(np.abs(targets - known_time))] = known_time
        event = _nearest_indices(time, targets)
    else:
        event = np.empty(0, dtype=np.int64)

    if tail_budget and time[-1] >= exposure_s:
        tail_start = max(float(exposure_s), float(time[0]))
        tail = _nearest_indices(time, np.geomspace(tail_start, time[-1], tail_budget))
    else:
        tail = np.empty(0, dtype=np.int64)
    # np.unique both removes duplicate nearest-neighbor choices and returns sorted
    # indices, which keeps later interpolation and plotting deterministic.
    indices = np.unique(np.concatenate((uniform, event, tail)))
    # The three budgets sum to max_points and uniform includes both endpoints.
    return indices.astype(np.int64)

def write_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    # Write completely to a temporary file before replacing the old result.
    # This reduces the chance of leaving half-written JSON after an interruption.
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def known_shot(shot):
    # These are conditions known before the experiment, not measured response
    # samples. They are allowed inputs even for the shot being held out.
    return {'shot_id':shot.shot_id,'diode':shot.diode,'dose_rate_rad_s':float(shot.dose_rate_rad_s),
            'exposure_s':float(shot.exposure_s),'bias_v':float(shot.bias_v),'load_ohm':float(shot.load_ohm),
            'trigger_s':float(shot.trigger_s),'polarity':float(shot.polarity),
            'time_col':shot.time_col,'response_col':shot.response_col,'trigger_verified':bool(getattr(shot,'trigger_verified',False)),
            'provenance':getattr(shot,'provenance',{})}

def raw_features(conditions):
    # Dose, duration, and resistance span orders of magnitude: log10 makes
    # a tenfold change one input unit. Bias stays in volts so its sign survives.
    # The dose floor prevents log10(0); ordinary training requires positive dose.
    return np.asarray([math.log10(max(conditions['dose_rate_rad_s'],1.)),math.log10(conditions['exposure_s']),
                       conditions['bias_v'], math.log10(conditions['load_ohm'])],dtype=np.float64)

def voltage_reference(conditions, preprocessing):
    # Predict the DC voltage level using a line fitted to TRAINING shots:
    # V_reference = intercept + slope * known bias. No held-out V is needed.
    coeff=preprocessing['voltage_reference']['coefficients_V']
    return float(coeff[0]+coeff[1]*conditions['bias_v'])

def proxy_current(shot, voltage_v, preprocessing):
    # Ohm's law supplies our supervised target in amperes after removing DC.
    # This is a load-current estimate, NOT a direct measurement of the added
    # radiation source. Xyce must still test the complete circuit voltage.
    return shot.polarity*(voltage_v-voltage_reference(known_shot(shot),preprocessing))/shot.load_ohm

def fit_preprocessing(shots, responses):
    # The caller passes training shots only. Saving these statistics lets the
    # held-out inputs use exactly the same scaling without learning from them.
    x=np.stack([raw_features(known_shot(s)) for s in shots])
    center=x.mean(axis=0)
    scale=x.std(axis=0)
    # Standardization gives (feature - mean) / standard deviation. If all
    # training shots share a feature, divide by 1 rather than nearly zero.
    scale=np.where(scale>1e-8,scale,1.)
    reference_x=[];reference_y=[];reference_ids=[]
    for shot,(t,v) in zip(shots,responses):
        # Negative times are valid pre-trigger measurements. Their median
        # estimates the steady voltage before radiation for this training shot.
        before=t<0
        if before.any():
            reference_x.append([1.,shot.bias_v])
            reference_y.append(float(np.median(v[before])))
            reference_ids.append(shot.shot_id)
    if reference_x:
        design=np.asarray(reference_x)
        rank=int(np.linalg.matrix_rank(design))
        # Fitting both intercept and slope needs more than one bias value.
        # If the data cannot identify a slope, use one shared voltage offset.
        if rank<2:
            coeff=[float(np.mean(reference_y)),0.]
            method='Constant training-shot mean pretrigger median; bias slope unidentified (rank deficient)'
        else:
            coeff=np.linalg.lstsq(design,np.asarray(reference_y),rcond=None)[0].tolist()
            method='OLS of training-shot pretrigger voltage medians on [1, known bias V]; equal shot weights'
    else:
        coeff=[0.,1.]
        rank=0
        method='No training pretrigger samples: fixed known-bias reference assumption'
    prep={'feature_names':FEATURE_NAMES,'feature_center':center.tolist(),'feature_scale':scale.tolist(),
          'feature_dose_floor_rad_s':1.,'fitted_on_shots':[s.shot_id for s in shots],
          'voltage_reference':{'coefficients_V':coeff,'method':method,'design_rank':rank,'fitted_on_shots':reference_ids},
          'current_scale_floor_A':1e-12,'smoothing':'none','response_alignment':'none'}
    # One RMS scale per training shot makes the loss relative to its size.
    # This does NOT guarantee balanced influence on shared model parameters:
    # long quiet records can have a tiny RMS even when their pulse is large.
    # The 1e-12 A floor avoids division by zero for a nearly flat training trace.
    prep['training_current_rms_A']={s.shot_id:max(float(np.sqrt(np.mean(proxy_current(s,v,prep)**2))),1e-12)
                                    for s,(_,v) in zip(shots,responses)}
    return prep

def tensor_inputs(time_s, conditions, preprocessing):
    # For M times: t, dose, exposure each have shape [M, 1]; features are [M, 4].
    # expand repeats one shot's four conditions alongside every requested time.
    # float64 matches the model's double precision for physics derivatives.
    t=torch.as_tensor(np.asarray(time_s).copy(),dtype=torch.float64).reshape(-1,1)
    f=(raw_features(conditions)-np.asarray(preprocessing['feature_center']))/np.asarray(preprocessing['feature_scale'])
    f=torch.as_tensor(f,dtype=torch.float64).reshape(1,-1).expand(len(t),-1)
    return t,f,torch.full_like(t,conditions['dose_rate_rad_s']),torch.full_like(t,conditions['exposure_s'])

def semantic_model_hash(checkpoint):
    # A SHA-256 fingerprint identifies weights and the state needed to predict.
    # It avoids depending on timestamps or the binary checkpoint file layout.
    h=hashlib.sha256()
    for key,tensor in sorted(checkpoint['model_state'].items()):
        a=tensor.detach().cpu().contiguous().numpy()
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    keys=['model_config','preprocessing','training_shots','training_file_sha256','baseline','feature_names']
    if 'source_calibration' in checkpoint: keys.append('source_calibration')
    if 'radiation_profiles' in checkpoint: keys.append('radiation_profiles')
    if 'circuit_model' in checkpoint: keys += ['circuit_model','run_config']
    for key in keys:
        h.update(json.dumps(checkpoint[key],sort_keys=True,allow_nan=False).encode())
    return h.hexdigest()

def save_checkpoint(path, value):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)

def model_from_checkpoint(checkpoint):
    model=RadiationPINN(ModelConfig.from_dict(checkpoint['model_config']),feature_dim=len(FEATURE_NAMES)).double()
    model.load_state_dict(checkpoint['model_state'])
    # eval() selects prediction behavior in PyTorch. It does not disable
    # derivatives; spatial derivatives are still required to compute current.
    model.eval()
    return model

def observation_sign(conditions, calibration):
    # If enabled, this empirical sign was learned from training shots grouped
    # by known bias. An unseen bias uses the shared training-derived fallback.
    for group in calibration.get('bias_groups',[]):
        if conditions['bias_v']==group['bias_v']:
            return float(group['sign'])
    return float(calibration.get('fallback_sign',1.))

def radiation_profile_from_checkpoint(checkpoint, conditions=None):
    """Recover an independent PCD input without opening any measurement file."""
    if checkpoint.get('model_config', {}).get('radiation_input', 'rounded') != 'pcd':
        return None
    conditions = checkpoint['heldout_conditions'] if conditions is None else conditions
    identity = conditions.get('shot_id')
    values = checkpoint.get('radiation_profiles', {}).get(identity)
    if values is None:
        raise ValueError(f'No saved independent PCD input for {identity}; supply a checkpoint containing that shot')
    return RadiationProfile.from_dict(values)

def radiation_grid_options(profile):
    if profile is None:
        return {}
    return {'radiation_start_s': profile.origin_s, 'radiation_end_s': profile.end_s}

def predict_checkpoint(checkpoint, time_s=None, conditions=None):
    # A saved checkpoint already contains the model, scaling, conditions, time
    # grid, and baseline. Inference here needs no measured response CSV.
    if isinstance(checkpoint,(str,Path)): checkpoint=load_checkpoint(checkpoint)
    t=np.asarray(checkpoint['requested_time_s'] if time_s is None else time_s,dtype=float)
    c=checkpoint['heldout_conditions'] if conditions is None else conditions
    if c['diode']!=checkpoint['heldout_conditions']['diode']:
        raise ValueError('Checkpoint is for a single diode; cross-diode inference is a separate experiment')
    model=model_from_checkpoint(checkpoint)
    profile=radiation_profile_from_checkpoint(checkpoint,c)
    values=[]
    # Current includes carrier-density gradients at the device boundaries.
    # Keep autograd available to calculate those slopes, but do not backpropagate
    # a loss or update weights. Blocks limit memory; detach releases each graph.
    with torch.enable_grad():
        for block in np.array_split(t,max(1,math.ceil(len(t)/1024))):
            args=tensor_inputs(block,c,checkpoint['preprocessing'])
            values.append(model(*args,radiation_profile=profile).detach().cpu().numpy().reshape(-1))
    prediction=np.concatenate(values)*observation_sign(c,checkpoint.get('source_calibration',{}))
    if not np.isfinite(prediction).all(): raise FloatingPointError('Checkpoint inference returned nonfinite current')
    return t,prediction,predict_baseline(checkpoint['baseline'],t,dose_rate_rad_s=c['dose_rate_rad_s'],exposure_s=c['exposure_s'],load_ohm=c['load_ohm'],bias_v=c['bias_v'])

def predict_voltage_checkpoint(checkpoint, time_s=None, conditions=None):
    """Predict current and circuit voltage without opening any response files."""
    if isinstance(checkpoint,(str,Path)): checkpoint=load_checkpoint(checkpoint)
    requested=np.asarray(checkpoint['requested_time_s'] if time_s is None else time_s,dtype=float)
    conditions=checkpoint['heldout_conditions'] if conditions is None else conditions
    circuit=circuit_from_checkpoint(checkpoint)
    profile=radiation_profile_from_checkpoint(checkpoint,conditions)
    grid=circuit.integration_grid(requested,conditions['exposure_s'],**radiation_grid_options(profile))
    _,current,_=predict_checkpoint(checkpoint,grid,conditions)
    with torch.no_grad():
        voltage=circuit.simulate(torch.as_tensor(grid,dtype=torch.float64),
                                 torch.as_tensor(current,dtype=torch.float64),
                                 load_ohm=conditions['load_ohm'],bias_v=conditions['bias_v'])
    indices=np.searchsorted(grid,requested)
    return requested,current[indices],voltage.detach().cpu().numpy()[indices]

def _training_indices(t, exposure, n, *, radiation_profile=None):
    # Sampling uses known time/exposure only. Include trigger vicinity alongside the full window.
    uniform=np.linspace(0,len(t)-1,min(n,len(t)),dtype=int)
    start=0. if radiation_profile is None else radiation_profile.origin_s
    end=5*exposure if radiation_profile is None else max(5*exposure,radiation_profile.end_s+2*exposure)
    event=np.flatnonzero((t>=start)&(t<=end))
    if len(event)>n: event=event[np.linspace(0,len(event)-1,n,dtype=int)]
    return np.unique(np.concatenate([uniform,event]))

def sample_collocation_times(n, end_s, exposure_s, profile=None):
    """Fixed input-only ADE sampling, shared with the operations profiler."""
    start=0. if profile is None else profile.origin_s
    early_end=2*exposure_s if profile is None else profile.end_s+(profile.end_s-start)
    times=start+torch.rand((n,1),dtype=torch.float64)*(end_s-start)
    times[:n//2]=start+torch.rand((n//2,1),dtype=torch.float64)*(early_end-start)
    return times



@dataclass
class RunConfig:
    """Fixed settings chosen before opening any held-out diode response."""
    epochs: int = 1000
    model: dict = field(default_factory=lambda: {'hidden': 8, 'depth': 8, 'radiation_input': 'pcd'})
    seed: int = 1729
    learning_rate: float = 0.001
    samples_per_shot: int = 128
    collocation_per_shot: int = 32
    data_weight: float = 100.0
    physics_weight: float = 0.1
    grad_clip: float = 10.0
    checkpoint_every: int = 25
    prediction_grid_points: int = 4096
    baseline_template_points: int = 2048
    refine_current_initialization: bool = True
    threads: int = 1
    circuit_settings: dict = field(default_factory=dict)
    target_mode: str = 'voltage'
    circuit_mode: str = 'report-node'
    training_target: str = 'raw'
    calibrate_observation: bool = False

    def validate(self):
        for key in ('epochs','samples_per_shot','collocation_per_shot','checkpoint_every',
                    'prediction_grid_points','baseline_template_points','threads'):
            if type(getattr(self,key)) is not int or getattr(self,key)<1:
                raise ValueError(key+' must be a positive integer')
        for key in ('learning_rate','data_weight','grad_clip'):
            if not np.isfinite(getattr(self,key)) or getattr(self,key)<=0:
                raise ValueError(key+' must be positive and finite')
        if not np.isfinite(self.physics_weight) or self.physics_weight<0:
            raise ValueError('physics_weight must be finite and nonnegative')
        if type(self.refine_current_initialization) is not bool:
            raise ValueError('refine_current_initialization must be boolean')
        if self.prediction_grid_points<8 or self.baseline_template_points<8:
            raise ValueError('Prediction grids require at least eight points')
        if (self.target_mode,self.circuit_mode,self.training_target,self.calibrate_observation)!=('voltage','report-node','raw',False):
            raise ValueError('This package preserves native report-PCD full-waveform voltage training')
        if not isinstance(self.model,dict) or self.model.get('radiation_input','pcd')!='pcd':
            raise ValueError('An independent PCD radiation input is required')
        self.model={**self.model,'radiation_input':'pcd'}
        ModelConfig.from_dict(self.model)
        CircuitConfig.from_dict({**self.circuit_settings,'measurement_mode':self.circuit_mode})
        return self


def load_checkpoint(path):
    checkpoint=torch.load(Path(path),map_location='cpu',weights_only=True)
    if checkpoint.get('format_version') not in (1,2):
        raise ValueError('Unsupported checkpoint format')
    if checkpoint.get('model_sha256')!=semantic_model_hash(checkpoint):
        raise ValueError('Checkpoint identity does not match its contents')
    return checkpoint


def _source_identity():
    return {'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),
            'source_sha256':{p.name:sha256(p) for p in sorted(ROOT.glob('*.py'))},
            'circuit_sha256':sha256(ROOT/'3Diodes.lib')}


def verify_frozen(fold_dir):
    fold=Path(fold_dir)
    receipt=json.loads((fold/'frozen.json').read_text())
    if receipt.get('status')!='prediction_frozen_before_heldout_response_access' or receipt.get('prediction_backend')!='native':
        raise ValueError('Missing native prediction freeze')
    for name,digest in receipt['files'].items():
        if Path(name).name!=name or (fold/name).is_symlink() or sha256(fold/name)!=digest:
            raise ValueError('Frozen artifact changed: '+name)
    cp=load_checkpoint(fold/'checkpoint.pt')
    if cp['model_sha256']!=receipt['model_sha256']:
        raise ValueError('Frozen model identity changed')
    return receipt


def train_fold(shots, heldout_id, config, fold_dir, *, radiation_profiles=None):
    """Fit N-1 entire shots, freeze predictions, then return the new fold path.

    No held-out diode response is loaded or hashed. None means an explicitly
    labeled all-selected-shots fit for later inference, not a validation fold.
    """
    config=(RunConfig(**config) if isinstance(config,dict) else config).validate()
    shots=list(shots)
    if not shots or len({s.shot_id for s in shots})!=len(shots):
        raise ValueError('Provide distinct complete shots')
    if len({s.diode for s in shots})!=1 or shots[0].diode!='SMAJ400A':
        raise ValueError('Main cohort must contain only SMAJ400A shots')
    if any(s.dose_rate_rad_s<=0 for s in shots):
        raise ValueError('Training requires positive known radiation dose rates')
    matches=[s for s in shots if s.shot_id==heldout_id] if heldout_id is not None else [shots[0]]
    if len(matches)!=1:
        raise ValueError('Held-out shot must occur exactly once')
    query=matches[0]
    training=[s for s in shots if s.shot_id!=heldout_id] if heldout_id is not None else shots
    if not training:
        raise ValueError('LOOCV needs at least two shots')
    fold=Path(fold_dir).resolve()
    if 'results' not in fold.parts:
        raise ValueError('Generated output must be under a results/ directory')
    if any(p.is_symlink() for p in [Path(fold_dir),*Path(fold_dir).parents]):
        raise ValueError('Output must not traverse symlinks')
    fold.mkdir(parents=True,exist_ok=False)
    circuit_config=CircuitConfig.from_dict({**config.circuit_settings,'measurement_mode':config.circuit_mode})
    library=ROOT/'3Diodes.lib'
    circuit=SMAJ400ACircuit(circuit_config,library_path=library)
    circuit_metadata={**circuit.provenance(),'config':circuit_config.to_dict(),
        'library_parameters':circuit.library_parameters,'library_sha256':sha256(library),
        'mapping_status':'Reported electrode/readout mapping; ideal bias supply, no cable',
        'voltage_mapping':'Fixed metadata polarity * raw measured voltage; no DC subtraction'}
    if radiation_profiles is None:
        profiles={s.shot_id:RadiationProfile.from_dict(load_profile(s)) for s in shots}
    else:
        if set(radiation_profiles)!={s.shot_id for s in shots}:
            raise ValueError('Independent profile IDs must match selected shots')
        profiles={k:RadiationProfile.from_dict(v) for k,v in radiation_profiles.items()}
        for profile in profiles.values():
            if profile.audit.get('diode_response_read') is not False or profile.audit.get('response_selected_shift_s')!=0.:
                raise ValueError('Radiation profiles require independent-input provenance')
    full_requested=load_time_grid(query)
    requested=full_requested[select_time_indices(full_requested,query.exposure_s,config.prediction_grid_points)]
    requested=circuit.integration_grid(requested,query.exposure_s,**radiation_grid_options(profiles[query.shot_id]))
    if len(requested)<2:
        raise ValueError('Prediction needs at least two distinct timestamps')
    responses=[load_response(s) for s in training]
    preprocessing=fit_preprocessing(training,responses)
    preprocessing['voltage_scale_floor_V']=1e-3
    preprocessing['training_voltage_scale_V']={s.shot_id:max(float(np.ptp(v)),1e-3) for s,(_,v) in zip(training,responses)}
    preprocessing['voltage_loss_scaling']='Per-training-shot voltage range, floor 1 mV; no DC subtraction'
    hashes={s.shot_id:sha256(s.csv_path) for s in training}
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    model_config=ModelConfig.from_dict(config.model)
    model=RadiationPINN(model_config,feature_dim=len(FEATURE_NAMES)).double()
    optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
    baseline=fit_baseline(training,[(t,v-voltage_reference(known_shot(s),preprocessing)) for s,(t,v) in zip(training,responses)],max_points=config.baseline_template_points)
    batches=make_batches(training,responses,preprocessing,config,circuit,tensor_inputs,_training_indices,profiles=profiles)
    calibration=initialize_current(model,batches,circuit,calibrate_sign=False,refine_area=config.refine_current_initialization)
    history=[]; begin=time.monotonic(); model.train()
    for epoch in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        losses=[]; pdes=[]
        for shot,batch in zip(training,batches):
            sign=observation_sign(known_shot(shot),calibration)
            current=model(*batch.inputs,radiation_profile=batch.radiation_profile)*sign
            losses.append(voltage_loss(current,batch,circuit))
            n=config.collocation_per_shot
            profile=profiles[shot.shot_id]
            tc=sample_collocation_times(n,batch.end_s,shot.exposure_s,profile)
            xi=torch.rand((n,1),dtype=torch.float64)
            _,f,d,e=tensor_inputs(tc.detach().numpy(),known_shot(shot),preprocessing)
            residual=model.residual(xi,tc,f,d,e,radiation_profile=profile)
            residual=residual/max(shot.dose_rate_rad_s/model_config.dose_reference_rad_s,1e-12)
            pdes.append(torch.mean(residual**2))
        loss_data=torch.stack(losses).mean(); loss_pde=torch.stack(pdes).mean()
        loss=config.data_weight*loss_data+config.physics_weight*loss_pde
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),config.grad_clip,error_if_nonfinite=True)
        optimizer.step()
        history.append({'epoch':epoch+1,'loss':float(loss.detach()),'data_loss':float(loss_data.detach()),
            'pde_loss':float(loss_pde.detach()),'gradient_norm_before_clip':float(grad),'data_target':'measured_voltage'})
        if (epoch+1)%config.checkpoint_every==0 or epoch+1==config.epochs:
            print(f'{query.shot_id}: update {epoch+1}/{config.epochs}, loss={history[-1]["loss"]:.6g}',file=sys.stderr,flush=True)
    cp={'format_version':2,'model_state':model.state_dict(),'completed_epochs':config.epochs,
        'model_config':model_config.to_dict(),'run_config':asdict(config),'feature_names':FEATURE_NAMES,
        'preprocessing':preprocessing,'source_calibration':calibration,'training_shots':[s.shot_id for s in training],
        'training_conditions':[known_shot(s) for s in training],'training_file_sha256':hashes,
        'heldout_conditions':known_shot(query),'requested_time_s':requested.tolist(),'baseline':baseline,
        'radiation_profiles':{k:v.to_dict() for k,v in profiles.items()},'circuit_model':circuit_metadata,
        'training_scope':'whole-shot-loocv' if heldout_id is not None else 'all-selected-shots',
        'heldout_id':heldout_id,'selection':'fixed final update; no held-out response selection',
        'reproducibility':_source_identity(),'training_runtime_s':time.monotonic()-begin,
        'units':{'time':'s','current':'A','voltage':'V','dose_rate':'rad(Si)/s'}}
    cp['model_sha256']=semantic_model_hash(cp)
    save_checkpoint(fold/'checkpoint.pt',cp)
    t,current,voltage=predict_voltage_checkpoint(cp)
    np.savez_compressed(fold/'prediction.npz',time_s=t,current_a=current,voltage_v=voltage)
    (fold/'3Diodes.lib').write_bytes(library.read_bytes())
    write_json(fold/'training_history.json',history)
    write_json(fold/'frozen.json',{'status':'prediction_frozen_before_heldout_response_access','prediction_backend':'native',
        'model_sha256':cp['model_sha256'],'training_shots':cp['training_shots'],'heldout_id':heldout_id,
        'training_scope':cp['training_scope'],'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'files':{name:sha256(fold/name) for name in ['checkpoint.pt','prediction.npz','3Diodes.lib']}})
    verify_frozen(fold)
    return fold


def train_all(shots, config, output):
    """Fit all supplied shots for new-input inference; this is not LOOCV."""
    return train_fold(shots,None,config,output)


def predict(checkpoint, conditions=None, time_s=None, radiation_profile=None):
    """Return time/current/voltage for known inputs, without opening a response."""
    cp=load_checkpoint(checkpoint) if isinstance(checkpoint,(str,Path)) else checkpoint
    cp=dict(cp)
    torch.set_num_threads(int(cp['run_config'].get('threads',1)))
    conditions=cp['heldout_conditions'] if conditions is None else conditions
    if isinstance(conditions,Shot):
        conditions=known_shot(conditions)
    for key in ('dose_rate_rad_s','exposure_s','bias_v','load_ohm'):
        if key not in conditions or not np.isfinite(conditions[key]):
            raise ValueError('Missing/nonfinite condition: '+key)
    if conditions['exposure_s']<=0 or conditions['load_ohm']<=0 or conditions['dose_rate_rad_s']<0:
        raise ValueError('Exposure/load must be positive; dose must be nonnegative')
    requested=np.asarray(cp['requested_time_s'] if time_s is None else time_s,dtype=float)
    if requested.ndim!=1 or len(requested)<2 or not np.isfinite(requested).all() or np.any(np.diff(requested)<=0):
        raise ValueError('Requested times must be finite, distinct and increasing')
    if radiation_profile is not None:
        profile=RadiationProfile.from_dict(radiation_profile)
        if profile.audit.get('diode_response_read') is not False or profile.audit.get('response_selected_shift_s')!=0.:
            raise ValueError('PCD profile must be independent of diode response')
        cp['radiation_profiles']={conditions['shot_id']:profile.to_dict()}
    return predict_voltage_checkpoint(cp,requested,conditions)

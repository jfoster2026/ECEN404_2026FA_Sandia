"""Differentiable nominal-temperature SMAJ400A circuit (V, A, s).

Retains the existing package L, DFOR Rs/CJO/TT, leakage and static avalanche
branches. No extra capacitor or correction current. The public Xyce level-1
reference gives the diode laws: https://xyce.sandia.gov/files/xyce/Xyce_Reference_Guide_7.6.pdf
This independent implementation uses backward Euler, not adaptive Gear. Verify
known-current agreement with Xyce before interpreting training circuit accuracy.
Only source samples are differentiable. Initial state is the ZERO-source DC
operating point from known bias/load, never a measured response. Temperature is
restricted to nominal 27 C; other temperatures require additional model laws.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import re
from typing import Any
import numpy as np
import torch
from torch import Tensor, nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EQUATIONS_SOURCE = 'https://xyce.sandia.gov/files/xyce/Xyce_Reference_Guide_7.6.pdf'
IMPLEMENTATION_SOURCE = 'https://github.com/Xyce/Xyce/blob/master/src/DeviceModelPKG/OpenModels/N_DEV_Diode.C'
BOLTZMANN_OVER_CHARGE = 8.617333262145e-5  # V/K
GMIN_S = 1e-12  # Default Xyce junction conductance, S
# Checkpoint inference works without a live library. Explicit training-library
# input is parsed, not assumed equal to these defaults; unsupported features fail.
_DEFAULT_LIBRARY = '''.SUBCKT SMAJ400A 7 1
L1 7 2 3.192E-009
D1 2 1 DFOR
D2 1 2 DLEAK
RZ 2 3 0.2468
D3 4 3 DBLOCK
EV 1 4 6 8 1
IBV 0 6 0.001
RBV 6 0 5.574E+005
D4 8 0 DBLOCK
IT 0 8 0.001
.MODEL DLEAK D
+ IS=1.369E-007 N=3.169E+004
.MODEL DBLOCK D
+ IS=1E-012 N=0.7949 RS=0.01094 XTI=0.1 EG=0.1 CJO=0
.MODEL DFOR D
+ IS=3.589E-010 N=2.906 BV=1000 IBV=0.001 RS=0.5194
+ XTI=3 EG=1.11 CJO=5.013E-011 M=0.3593 VJ=1.013 FC=0.5 TT=5.634E-009
.ENDS
'''

@dataclass(frozen=True)
class CircuitConfig:
    measurement_mode: str = 'diode-node'
    event_step_s: float = 1e-9
    event_duration_factor: float = 8.0
    pretrigger_points: int = 24
    tail_points: int = 160
    temperature_K: float = 300.15
    solver_relative_tolerance: float = 1e-11
    max_newton_iterations: int = 80

    def __post_init__(self):
        if self.measurement_mode not in ('diode-node', 'load-node', 'report-node'):
            raise ValueError('measurement_mode must be diode-node, load-node or report-node')
        for name in ('event_step_s', 'event_duration_factor', 'solver_relative_tolerance'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if abs(self.temperature_K-300.15) > 1e-9 or not math.isfinite(self.temperature_K):
            raise ValueError('Only nominal 27 C (300.15 K) is supported')
        for name in ('pretrigger_points', 'tail_points', 'max_newton_iterations'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError(f'{name} must be an integer >= 2')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        return cls(**values)

@dataclass(frozen=True)
class _Diode:
    saturation_a: float
    ideality: float
    resistance_ohm: float = 0.
    capacitance_f: float = 0.
    potential_v: float = 1.
    grading: float = .5
    forward_coefficient: float = .5
    transit_s: float = 0.
    breakdown_v: float | None = None
    breakdown_a: float = .001

def _load_library(path=None):
    """Parse numeric library; reject topology/features absent from this solver."""
    content = _DEFAULT_LIBRARY if path is None else Path(path).read_text()
    match = re.search(r'(?ims)^\s*\.SUBCKT\s+SMAJ400A\s+7\s+1\s*$\n(.*?)^\s*\.ENDS\b', content)
    if match is None:
        raise ValueError('Expected SMAJ400A 7 1 subcircuit')
    models, elements, active = {}, {}, None
    for original in match.group(1).splitlines():
        line = original.split(';', 1)[0].strip()
        if not line or line.startswith('*'):
            continue
        parts = line.upper().split()
        if parts[0] == '.MODEL':
            if len(parts) < 3 or parts[2] != 'D':
                raise ValueError('Only fixed level-1 diode models supported')
            active = parts[1]
            if active in models:
                raise ValueError('Duplicate model')
            models[active] = {}
            parameter_text = ' '.join(parts[3:])
        elif line.startswith('+'):
            if active is None:
                raise ValueError('Unexpected circuit continuation')
            parameter_text = line[1:].upper()
        else:
            active = None
            if parts[0] in elements:
                raise ValueError('Duplicate circuit element')
            elements[parts[0]] = parts[1:]
            continue
        parameter_pattern = r'([A-Z][A-Z0-9]*)\s*=\s*([^\s()]+)'
        unmatched = re.sub(parameter_pattern, '', parameter_text).replace('(', '').replace(')', '')
        if unmatched.strip():
            raise ValueError('Unrecognized diode parameter syntax')
        for name, raw in re.findall(parameter_pattern, parameter_text):
            if name in models[active]:
                raise ValueError(f'Duplicate diode parameter {name}')
            try:
                value = float(raw)
            except ValueError as error:
                raise ValueError('Library requires explicit numeric parameters') from error
            if not math.isfinite(value):
                raise ValueError('Nonfinite diode parameter')
            models[active][name] = value
    expected = {'L1':['7','2'], 'D1':['2','1','DFOR'], 'D2':['1','2','DLEAK'],
                'RZ':['2','3'], 'D3':['4','3','DBLOCK'], 'EV':['1','4','6','8','1'],
                'IBV':['0','6'], 'RBV':['6','0'], 'D4':['8','0','DBLOCK'], 'IT':['0','8']}
    if set(elements) != set(expected) or set(models) != {'DFOR','DLEAK','DBLOCK'}:
        raise ValueError('SMAJ400A topology changed; update and validate solver')
    for name, prefix in expected.items():
        values = elements[name]
        length = len(prefix) + (name in ('L1','RZ','IBV','RBV','IT'))
        if values[:len(prefix)] != prefix or len(values) != length:
            raise ValueError(f'Unsupported SMAJ400A topology at {name}')
    numeric = {name:float(elements[name][-1]) for name in ('L1','RZ','IBV','RBV','IT')}
    if not all(math.isfinite(v) and v > 0 for v in numeric.values()):
        raise ValueError('Library L/R/reference currents must be positive')
    allowed = {'IS','N','RS','CJO','VJ','M','FC','TT','BV','IBV','XTI','EG','LEVEL'}
    parsed = {}
    for name, values in models.items():
        if set(values)-allowed or values.get('LEVEL',1) != 1:
            raise ValueError(f'Unsupported parameters in {name}: {set(values)-allowed}')
        d = _Diode(values.get('IS',1e-14), values.get('N',1.), values.get('RS',0.),
                   values.get('CJO',0.), values.get('VJ',1.), values.get('M',.5),
                   values.get('FC',.5), values.get('TT',0.), values.get('BV'), values.get('IBV',.001))
        if (d.saturation_a <= 0 or d.ideality <= 0 or d.resistance_ohm < 0 or d.capacitance_f < 0
            or d.potential_v <= 0 or not 0 <= d.grading < 1 or not 0 <= d.forward_coefficient < 1
            or d.transit_s < 0 or (d.breakdown_v is not None and (d.breakdown_v <= 0 or d.breakdown_a <= 0))):
            raise ValueError(f'Invalid parameters in {name}')
        parsed[name] = d
    if parsed['DLEAK'].resistance_ohm != 0 or any(parsed[name].capacitance_f != 0
            or parsed[name].transit_s != 0 for name in ('DLEAK','DBLOCK')):
        raise ValueError('Reactive leakage/block models need new state formulation')
    digest = None if path is None else hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return parsed, numeric, {'models':models, 'elements':numeric}, digest

def _exponential(argument):
    # Guard Newton trial evaluations; accepted roots must stay below this range.
    if argument > 80:
        value = math.exp(80)
        return value*(1+argument-80), value
    value = math.exp(argument)
    return value, value

class _Laws:
    def __init__(self, config, diodes, elements):
        self.config, self.diodes, self.elements = config, diodes, elements
        self.vt = BOLTZMANN_OVER_CHARGE*config.temperature_K
        self.effective_breakdown = {}
        for name, d in diodes.items():
            if d.breakdown_v is not None:
                # Xyce uses NBV=1 by default in reverse breakdown, independently
                # of the forward ideality N. Match its nominal-temperature knee
                # adjustment (N_DEV_Diode.C updateTemperature).
                minimum_current = d.saturation_a*d.breakdown_v/self.vt
                if d.breakdown_a < minimum_current:
                    b = d.breakdown_v
                else:
                    b = d.breakdown_v-self.vt*math.log1p(d.breakdown_a/d.saturation_a)
                    for _ in range(25):
                        b = d.breakdown_v-self.vt*math.log(
                            d.breakdown_a/d.saturation_a+1-b/self.vt)
                        implied = d.saturation_a*(
                            math.exp((d.breakdown_v-b)/self.vt)-1+b/self.vt)
                        if abs(implied-d.breakdown_a) <= 1e-3*d.breakdown_a:
                            break
                self.effective_breakdown[name] = b
        d, reference = diodes['DBLOCK'], elements['IT']
        vj = d.ideality*self.vt*math.log1p(reference/d.saturation_a)
        for _ in range(8):
            current, conductance = self.current(vj,'DBLOCK')
            vj -= (current-reference)/conductance
        self.avalanche_offset_v = elements['IBV']*elements['RBV']-vj-d.resistance_ohm*reference

    def current(self, voltage, name='DFOR'):
        d = self.diodes[name]
        nv, breakdown = d.ideality*self.vt, self.effective_breakdown.get(name)
        if voltage >= -3*nv:
            exponential, derivative = _exponential(voltage/nv)
            current, conductance = d.saturation_a*(exponential-1), d.saturation_a*derivative/nv
        elif breakdown is None or voltage >= -breakdown:
            cube = (3*nv/(math.e*voltage))**3
            current, conductance = -d.saturation_a*(1+cube), 3*d.saturation_a*cube/voltage
        else:
            exponential, derivative = _exponential(-(breakdown+voltage)/self.vt)
            current, conductance = -d.saturation_a*exponential, d.saturation_a*derivative/self.vt
        return current+GMIN_S*voltage, conductance+GMIN_S

    def charge(self, voltage):
        d = self.diodes['DFOR']
        transition = d.forward_coefficient*d.potential_v
        if voltage < transition:
            base = 1-voltage/d.potential_v
            depletion = d.capacitance_f*d.potential_v*(1-base**(1-d.grading))/(1-d.grading)
            capacitance = d.capacitance_f*base**(-d.grading)
        else:
            fraction = 1-d.forward_coefficient
            q0 = d.capacitance_f*d.potential_v*(1-fraction**(1-d.grading))/(1-d.grading)
            c0 = d.capacitance_f*fraction**(-d.grading)
            delta, slope = voltage-transition, d.grading/(d.potential_v*fraction)
            depletion = q0+c0*(delta+.5*slope*delta*delta)
            capacitance = c0*(1+slope*delta)
        current, conductance = self.current(voltage)
        return depletion+d.transit_s*current, capacitance+d.transit_s*conductance

    def avalanche(self, internal_v):
        # DBLOCK + RZ carries current opposite DFOR. Return dI/d(-u).
        d = self.diodes['DBLOCK']
        resistance = self.elements['RZ']+d.resistance_ohm
        applied = -internal_v-self.avalanche_offset_v
        voltage = applied if applied <= 0 else min(applied,d.ideality*self.vt*math.log1p(applied/(resistance*d.saturation_a)))
        lo = min(applied,0.)
        hi = max(applied,0.)+resistance*(d.saturation_a+GMIN_S*abs(applied))+1e-12
        for _ in range(self.config.max_newton_iterations):
            current, conductance = self.current(voltage,'DBLOCK')
            residual = voltage+resistance*current-applied
            if abs(residual) <= self.config.solver_relative_tolerance*max(1.,abs(applied)):
                return current, conductance/(1+resistance*conductance)
            if residual > 0:
                hi = voltage
            else:
                lo = voltage
            proposal = voltage-residual/(1+resistance*conductance)
            voltage = proposal if lo < proposal < hi else .5*(lo+hi)
        raise RuntimeError('Static avalanche branch failed to converge')

    def accepted_root(self, voltage):
        d = self.diodes['DFOR']
        nv = d.ideality*self.vt
        if voltage/nv >= 80 or -(self.effective_breakdown.get('DFOR',math.inf)+voltage)/self.vt >= 80:
            raise RuntimeError('Root exceeds validated exponential range')

def _solve_step(laws, source, load, bias, previous_j, previous_q, previous_v, dt):
    """Algebraic-node elimination leaves a monotone junction-voltage root."""
    rs = laws.diodes['DFOR'].resistance_ohm
    ldt = 0. if dt is None else laws.elements['L1']/dt
    coefficient, right = load+ldt, load*source+bias+ldt*previous_j
    def evaluate(v):
        conduction, conductance = laws.current(v)
        charge, cap = laws.charge(v)
        branch = conduction if dt is None else conduction+(charge-previous_q)/dt
        branch_v = conductance if dt is None else conductance+cap/dt
        internal, internal_v = v+rs*branch, 1+rs*branch_v
        leakage, leakage_g = laws.current(-internal,'DLEAK')
        avalanche, avalanche_g = laws.avalanche(internal)
        total = branch-leakage-avalanche
        total_v = branch_v+(leakage_g+avalanche_g)*internal_v
        return coefficient*total+internal-right, coefficient*total_v+internal_v, total, charge, cap, total_v, leakage_g+avalanche_g
    lo, hi = previous_v-1., previous_v+1.
    for _ in range(60):
        low, high = evaluate(lo)[0], evaluate(hi)[0]
        if low <= 0 <= high:
            break
        width = hi-lo
        if low > 0:
            lo -= width
        if high < 0:
            hi += width
    else:
        raise RuntimeError('Could not bracket circuit root')
    v = min(max(previous_v,lo),hi)
    last_step = hi-lo
    tolerance = laws.config.solver_relative_tolerance*max(1.,abs(right))
    for _ in range(laws.config.max_newton_iterations):
        values = evaluate(v)
        residual, derivative = values[:2]
        # With large R / dt, subtracting consecutive charges reaches the
        # floating-point floor before the voltage-scaled residual tolerance.
        # Accept a Newton correction below a few ULPs of the solved voltage;
        # otherwise high-resistance steps can iterate forever at the same root.
        voltage_roundoff = 32 * np.finfo(float).eps * max(1., abs(v))
        if abs(residual) <= tolerance or abs(residual / derivative) <= voltage_roundoff:
            laws.accepted_root(v)
            _, _, total, charge, cap, total_v, other_g = values
            if dt is None:
                sensitivities = (0.,0.,0.,total_v,cap,0.)
            else:
                partial_q = (-1-rs*other_g)/dt
                internal_q = -rs/dt
                sensitivities = (load/derivative,ldt/derivative,
                    -(coefficient*partial_q+internal_q)/derivative,total_v,cap,partial_q)
            return v,total,charge,sensitivities
        if residual > 0:
            hi = v
        else:
            lo = v
        proposal = v-residual/derivative
        # A proposal can stay inside the bracket yet crawl through a steep
        # breakdown exponential. Require Newton steps to shrink; otherwise
        # bisect the bracket so large current transitions still make progress.
        next_v = (proposal if lo < proposal < hi
                  and abs(proposal-v) <= .5*last_step else .5*(lo+hi))
        last_step, v = abs(next_v-v), next_v
    raise RuntimeError(f'Implicit solve failed (source={source:g} A, dt={dt})')

class _CircuitFunction(torch.autograd.Function):
    """Discrete adjoint differentiates solved roots, not Newton iterations."""
    @staticmethod
    def forward(ctx, source, time, load, bias, laws):
        s, t = source.detach().double().cpu().numpy(), time.detach().double().cpu().numpy()
        state = np.empty((len(t),3),dtype=np.float64)  # Junction V, diode A, charge C
        sensitivity = np.zeros((len(t),6),dtype=np.float64)
        initial = _solve_step(laws,0.,load,bias,0.,0.,bias,None)
        state[0] = initial[:3]
        for k in range(1,len(t)):
            v,j,q,derivatives = _solve_step(laws,s[k],load,bias,state[k-1,1],state[k-1,2],state[k-1,0],t[k]-t[k-1])
            state[k], sensitivity[k] = (v,j,q),derivatives
        voltage = load*(s-state[:,1])+bias
        voltage[0] = bias-load*state[0,1]
        ctx.sensitivity, ctx.load = sensitivity,load
        ctx.source_device, ctx.source_dtype = source.device,source.dtype
        return tuple(torch.as_tensor(a.copy(),dtype=source.dtype,device=source.device)
                     for a in (voltage,state[:,0],state[:,1],state[:,2]))

    @staticmethod
    def backward(ctx, grad_voltage, grad_junction, grad_current, grad_charge):
        n = len(ctx.sensitivity)
        gv,gvi,gj,gq = [np.zeros(n) if g is None else g.detach().double().cpu().numpy()
                        for g in (grad_voltage,grad_junction,grad_current,grad_charge)]
        result, adjoint_j, adjoint_q = np.zeros(n,dtype=np.float64),0.,0.
        for k in range(n-1,0,-1):
            vs,vpj,vpq,jv,qv,jpq = ctx.sensitivity[k]
            adjoint_j += gj[k]-ctx.load*gv[k]
            adjoint_q += gq[k]
            adjoint_v = gvi[k]+adjoint_j*jv+adjoint_q*qv
            result[k] = ctx.load*gv[k]+adjoint_v*vs
            next_q = adjoint_v*vpq+adjoint_j*jpq
            adjoint_j, adjoint_q = adjoint_v*vpj,next_q
        gradient = torch.as_tensor(result,device=ctx.source_device,dtype=ctx.source_dtype)
        return gradient,None,None,None,None

def _time_values(time_s):
    t = time_s.detach().double().cpu().numpy() if isinstance(time_s,Tensor) else np.asarray(time_s,dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Time must be a finite strictly increasing one-dimensional grid')
    return t

def integration_grid(time_s, exposure_s, config=None, *,
                     radiation_start_s=None, radiation_end_s=None):
    """Keep requested knots/negative time; fine event plus geometric long tail.

    Source current must be evaluated on this grid: interpolating sparse prompt
    current knots can miss the radiation pulse. Grid uses time/known exposure
    only, with no voltage-dependent selection or alignment. Optional radiation
    start/end are known independent input boundaries in the same physical time
    coordinate, including a negative PCD leading shoulder. Omitted boundaries
    preserve the legacy zero-trigger grid exactly.
    """
    config, t = config or CircuitConfig(),_time_values(time_s)
    exposure = float(exposure_s)
    if not math.isfinite(exposure) or exposure <= 0:
        raise ValueError('exposure_s must be positive and finite')
    explicit_radiation = radiation_start_s is not None or radiation_end_s is not None
    start = 0. if radiation_start_s is None else float(radiation_start_s)
    end = start+exposure if radiation_end_s is None else float(radiation_end_s)
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError('Known radiation boundaries must be finite and end after start')
    # Include the entire known input history even for positive-only requests.
    lo,hi,knots = min(float(t[0]),start),float(t[-1]),[t]
    if lo < 0:
        knots.append(np.linspace(lo,min(0.,hi),config.pretrigger_points))
    if hi >= start:
        event_limit = start+config.event_duration_factor*exposure
        if explicit_radiation:
            event_limit = max(event_limit,end)
        event_end, event_start = min(hi,event_limit),max(lo,start)
        if event_end >= event_start:
            intervals = max(1,math.ceil((event_end-event_start)/config.event_step_s))
            if intervals > 20000:
                raise ValueError('Event grid exceeds 20,000 steps; review fixed resolution')
            knots.append(np.linspace(event_start,event_end,intervals+1))
        if lo <= end <= hi:
            knots.append(np.array([end]))
        if lo <= start <= hi:
            knots.append(np.array([start]))
        tail_start = max(event_end,lo,config.event_step_s)
        if hi > tail_start:
            knots.append(np.geomspace(tail_start,hi,config.tail_points))
    # Keep every supplied timestamp exactly. A generated knot can differ from
    # a supplied one by only one ULP (e.g. two linspace computations at 40 ns).
    # Such artificial tiny timesteps amplify charge-subtraction roundoff.
    # Near zero, linspace subtraction inherits roundoff from its endpoints,
    # not from the tiny resulting timestamp. Use that construction scale when
    # discarding GENERATED neighbors; every requested timestamp stays exact.
    construction_scale = max(abs(lo), abs(hi), abs(hi-lo), exposure, config.event_step_s)
    generated_tolerance = 32 * np.finfo(float).eps * construction_scale
    generated = np.unique(np.concatenate(knots[1:])) if len(knots) > 1 else np.empty(0)
    generated = generated[(generated >= lo) & (generated <= hi)]
    if len(generated):
        insertion = np.searchsorted(t, generated)
        left = t[np.maximum(insertion - 1, 0)]
        right = t[np.minimum(insertion, len(t) - 1)]
        tolerance = generated_tolerance
        distinct = np.minimum(np.abs(generated-left), np.abs(generated-right)) > tolerance
        needed_trigger = (generated == start) & (t[0] > start)
        generated = generated[distinct | needed_trigger]
    clean = []
    for value in generated:
        tolerance = generated_tolerance
        if not clean or value - clean[-1] > tolerance:
            clean.append(value)
    values = np.sort(np.r_[t, clean])
    return torch.as_tensor(values,dtype=torch.float64,device=time_s.device) if isinstance(time_s,Tensor) else values

class SMAJ400ACircuit(nn.Module):
    """Fixed circuit driven by source 0 -> TRIG, using explicit measurement mode.

    Diode-node: diode cathode at ground, RLOAD to bias; observable=terminal V.
    Load-node: RLOAD to ground, cathode at -bias; observable=terminal V-bias.
    Both legacy modes have V_terminal=R*(I_source-I_diode)+bias.
    Report-node uses positive cathode-to-anode radiation current: grounded
    anode/cathode observation at zero bias gives -V_terminal; a stiff +B
    cathode/anode observation at reverse bias gives V_terminal-bias.
    The report mapping is fixed from the setup, never a held-out response.
    Coax and finite reverse-bias supply dynamics are not included.

    Explicit calibration permits only bounded DFOR CJO/TT/RS changes. Saved
    parameter dictionaries can replay that same circuit without a live file.
    """
    def __init__(self, config=None, library_path=None, *, allow_calibrated_parameters=False,
                 library_parameters=None):
        super().__init__()
        if library_path is not None and library_parameters is not None:
            raise ValueError('Choose a library path or in-memory parameters, not both')
        self.config = config or CircuitConfig()
        self.library_path = None if library_path is None else Path(library_path)
        diodes,elements,self.library_parameters,self.library_sha256 = _load_library(self.library_path)
        if self.library_path is not None or library_parameters is not None:
            supported_parameters = _load_library()[2]
            if library_parameters is not None:
                self.library_parameters = deepcopy(library_parameters)
            if self.library_parameters != supported_parameters:
                if not allow_calibrated_parameters:
                    raise ValueError('Circuit library parameters differ from the supported fixed SMAJ400A model; explicitly opt in to bounded calibration')
                raise ValueError('This compact package supports the unchanged fixed SMAJ400A circuit only')
        self._laws = _Laws(self.config,diodes,elements)

    def provenance(self):
        result = {'config':self.config.to_dict(),'library_sha256':self.library_sha256,
                'library_parameters':self.library_parameters,'equations_source':EQUATIONS_SOURCE,
                'diode_implementation_source':IMPLEMENTATION_SOURCE,
                'integrator':'implicit backward Euler with discrete implicit adjoint',
                'initialization':'zero-source DC operating point from known bias/load',
                'temperature_scope':'nominal 27 C only',
                'mapping_status':'provisional measurement-node assumption; confirm probe terminals'}
        if self.config.measurement_mode == 'report-node':
            result.update(
                mapping_status='Reported electrode mapping; ideal reverse-bias cathode supply',
                source_direction='Positive radiation current flows cathode to anode',
                observable='Zero bias: cathode voltage with grounded anode; reverse bias: anode voltage with cathode at -bias_v',
                omitted_setup='Coax delay/reflections, scope input capacitance, finite 1 kOhm/1.45 uF bias network')
        return result

    def integration_grid(self,time_s,exposure_s,*,radiation_start_s=None,radiation_end_s=None):
        return integration_grid(time_s,exposure_s,self.config,
            radiation_start_s=radiation_start_s,radiation_end_s=radiation_end_s)

    def simulate(self,time_s,source_current_a,*,load_ohm,bias_v=0.,exposure_s=None,return_state=False):
        """Solve supplied grid exactly, without internal response-based refinement.

        Source accepts (N,) or (N,1) floating tensors. Roots use float64 and
        gradients return in source dtype/device. First source value must be zero.
        """
        values = _time_values(time_s)
        load,bias = float(load_ohm),float(bias_v)
        if not math.isfinite(load) or load <= 0 or not math.isfinite(bias):
            raise ValueError('Known load must be positive and finite; bias must be finite')
        if self.config.measurement_mode == 'report-node' and bias > 0:
            raise ValueError('report-node requires zero or signed negative reverse bias')
        source = source_current_a if isinstance(source_current_a,Tensor) else torch.as_tensor(source_current_a,dtype=torch.float64)
        if source.ndim == 2 and source.shape[1] == 1:
            source = source[:,0]
        if source.ndim != 1 or len(source) != len(values) or not source.is_floating_point():
            raise ValueError('Source must be a floating vector matching time')
        if not bool(torch.isfinite(source).all()):
            raise ValueError('Source must be finite')
        if float(source[0].detach()) != 0.:
            raise ValueError('First source sample must be zero for zero-source DC initialization')
        time = torch.as_tensor(values,dtype=torch.float64,device=source.device)
        terminal,junction,current,charge = _CircuitFunction.apply(source,time,load,bias,self._laws)
        if self.config.measurement_mode == 'report-node':
            observable = -terminal if bias == 0. else terminal-bias
        else:
            observable = terminal if self.config.measurement_mode == 'diode-node' else terminal-bias
        if not return_state:
            return observable
        return observable,{'terminal_voltage_v':terminal,'junction_voltage_v':junction,
                           'diode_current_a':current,'junction_charge_c':charge,
                           'time_s':time,'source_current_a':source}
    forward = simulate


def radiation_grid_options(profile):
    return {} if profile is None else {'radiation_start_s': profile.origin_s, 'radiation_end_s': profile.end_s}

"""Measured-voltage supervision through the existing diode circuit.

This module holds the new training objective; pipeline.py still owns the fold
boundary. Only admitted training shots are passed here. Xyce is never needed
for training, and no equivalent-current target is reconstructed.
"""
from dataclasses import dataclass
import numpy as np
import torch



@dataclass
class VoltageBatch:
    shot: object
    inputs: tuple
    time_s: torch.Tensor
    measured_v: torch.Tensor
    measured_indices: torch.Tensor
    scale_v: float
    end_s: float
    radiation_profile: object = None


def make_batches(shots, responses, preprocessing, config, circuit,
                 tensor_inputs, training_indices, *, profiles=None):
    """Keep measured samples for loss; add time-only points for circuit dynamics."""
    profiles = profiles or {}
    batches = []
    for shot, (time, voltage) in zip(shots, responses):
        profile = profiles.get(shot.shot_id)
        options = {} if profile is None else {'radiation_profile': profile}
        selected = training_indices(time, shot.exposure_s, config.samples_per_shot, **options)
        measured_time = time[selected]
        grid = circuit.integration_grid(measured_time, shot.exposure_s,
                                        **radiation_grid_options(profile))
        indices = np.searchsorted(grid, measured_time)
        if not np.array_equal(grid[indices], measured_time):
            raise ValueError("Circuit grid must preserve measured timestamps exactly")
        batches.append(VoltageBatch(
            shot=shot,
            inputs=tensor_inputs(grid, {
                'dose_rate_rad_s': shot.dose_rate_rad_s,
                'exposure_s': shot.exposure_s, 'bias_v': shot.bias_v,
                'load_ohm': shot.load_ohm}, preprocessing),
            time_s=torch.as_tensor(grid, dtype=torch.float64),
            measured_v=torch.as_tensor(shot.polarity * voltage[selected], dtype=torch.float64),
            measured_indices=torch.as_tensor(indices, dtype=torch.long),
            scale_v=preprocessing['training_voltage_scale_V'][shot.shot_id],
            end_s=max(float(time[-1]), 5 * shot.exposure_s),
            radiation_profile=profile))
    return batches


def voltage_loss(current_a, batch, circuit):
    """Normalized voltage MSE. Raw voltage retains its DC level and polarity."""
    predicted = circuit.simulate(batch.time_s, current_a.reshape(-1),
                                 load_ohm=batch.shot.load_ohm,
                                 bias_v=batch.shot.bias_v)
    residual = (predicted[batch.measured_indices] - batch.measured_v) / batch.scale_v
    return torch.mean(residual.square())


def initialize_current(model, batches, circuit, *, calibrate_sign, refine_area=False):
    """Fit one shared initial area through voltage, using TRAINING shots only.

    A small fixed logarithmic search avoids initializing against incompatible
    V/R targets. Circuit parameters and physical area bounds remain fixed.
    Optional source orientation is selected per known bias, as in the legacy
    workflow, but its criterion is now the measured-voltage loss. Enabling the
    prompt-ratio readout also enables local area refinement, even when
    refine_area is false; the original default branch remains unchanged.
    """
    if refine_area or model.config.learn_prompt_ratio:
        return _initialize_refined_current(model, batches, circuit, calibrate_sign=calibrate_sign)
    low, high = model.config.area_min_cm2, model.config.area_max_cm2
    areas = np.unique(np.r_[np.geomspace(low, high, 7),
                            model.config.area_initial_cm2])
    # Current is exactly proportional to area for a fixed initial carrier field.
    initial_area = float(model.area_cm2.detach())
    currents = [model(*batch.inputs,radiation_profile=batch.radiation_profile).detach().reshape(-1) / initial_area
                for batch in batches]
    biases = sorted({batch.shot.bias_v for batch in batches})
    signs = (1., -1.) if calibrate_sign else (1.,)
    candidates = []
    for area in areas:
        losses = {}
        for sign in signs:
            with torch.no_grad():
                losses[sign] = [float(voltage_loss(shape * float(area) * sign, batch, circuit))
                                for shape, batch in zip(currents, batches)]
        group_signs = {
            bias: min(signs, key=lambda sign: sum(
                value for value, batch in zip(losses[sign], batches)
                if batch.shot.bias_v == bias))
            for bias in biases}
        score = float(np.mean([losses[group_signs[batch.shot.bias_v]][i]
                               for i, batch in enumerate(batches)]))
        fallback = min(signs, key=lambda sign: sum(losses[sign]))
        candidates.append((score, float(area), group_signs, fallback))
    score, area, group_signs, fallback = min(candidates, key=lambda row: row[0])
    fraction = np.clip(np.log(area / low) / np.log(high / low), .001, .999)
    with torch.no_grad():
        model.area_raw.fill_(float(np.log(fraction / (1. - fraction))))
    actual_area = float(model.area_cm2.detach())
    with torch.no_grad():
        actual_loss = float(np.mean([
            float(voltage_loss(shape * actual_area * group_signs[batch.shot.bias_v], batch, circuit))
            for shape, batch in zip(currents, batches)]))
    return {
        'method': 'Training-only voltage-loss search of shared area and optional source sign',
        'fallback_sign': fallback,
        'bias_groups': [{'bias_v': bias, 'sign': group_signs[bias],
                         'training_shots': [b.shot.shot_id for b in batches
                                            if b.shot.bias_v == bias]}
                        for bias in biases],
        'initial_area_cm2': actual_area,
        'area_bounds_cm2': [low, high],
        'initial_voltage_loss': actual_loss,
        'area_search': [{'area_cm2': row[1], 'voltage_loss': row[0]} for row in candidates],
        'interpretation': ('Fixed documented K-to-A source; effective area initialized from training voltages only'
            if circuit.config.measurement_mode=='report-node' else
            'Empirical source orientation; measurement mapping remains provisional.')
    }



def _initialize_refined_current(model, batches, circuit, *, calibrate_sign):
    """Refine TRAINING-only area and, optionally, prompt/delayed balance.

    The carrier field is fixed during this small search. All trials use the same
    voltage loss as training; no response reconstruction or held-out data enters.
    """
    low, high = model.config.area_min_cm2, model.config.area_max_cm2
    areas = np.unique(np.r_[np.geomspace(low, high, 7), model.config.area_initial_cm2])
    initial_area = float(model.area_cm2.detach())
    initial_ratio = float(model.prompt_ratio.detach())
    with torch.no_grad():
        terms = [model.current(*b.inputs, radiation_profile=b.radiation_profile) for b in batches]
    prompt = [v["prompt"].detach().reshape(-1) / initial_area / initial_ratio for v in terms]
    delayed = [v["delayed"].detach().reshape(-1) / initial_area for v in terms]
    # Starting with unity gives deterministic preference to the simpler readout
    # when two settings tie. Endpoints are moved slightly inside for gradients.
    ratios = [1.0]
    if model.config.learn_prompt_ratio:
        ratios += [float(v) for v in np.geomspace(model.config.prompt_ratio_min,
                    model.config.prompt_ratio_max, 5) if not np.isclose(v, 1.0)]
    biases = sorted({b.shot.bias_v for b in batches})
    signs = (1., -1.) if calibrate_sign else (1.,)
    trials = []

    def evaluate(area, ratio):
        fraction = np.clip(np.log(area / low) / np.log(high / low), .001, .999)
        with torch.no_grad():
            model.area_raw.fill_(float(np.log(fraction / (1. - fraction))))
        actual_area = float(model.area_cm2.detach())
        currents = [(p * ratio + d) * actual_area for p, d in zip(prompt, delayed)]
        with torch.no_grad():
            losses = {sign: [float(voltage_loss(current * sign, batch, circuit))
                            for current, batch in zip(currents, batches)] for sign in signs}
        group_signs = {bias: min(signs, key=lambda sign: sum(
            value for value, batch in zip(losses[sign], batches) if batch.shot.bias_v == bias))
            for bias in biases}
        score = float(np.mean([losses[group_signs[b.shot.bias_v]][i] for i,b in enumerate(batches)]))
        trial = dict(area_cm2=actual_area, prompt_ratio=ratio, voltage_loss=score,
                     group_signs=group_signs, fallback=min(signs,key=lambda sign:sum(losses[sign])),
                     area_raw=float(model.area_raw.detach()))
        trials.append(trial)
        return trial

    for requested_ratio in ratios:
        if model.config.learn_prompt_ratio:
            model.set_prompt_ratio(requested_ratio)
        ratio = float(model.prompt_ratio.detach())
        coarse = [evaluate(area, ratio) for area in areas]
        best_index = min(range(len(coarse)), key=lambda i: coarse[i]["voltage_loss"])
        # One local log refinement between adjacent coarse levels. Retain all
        # coarse candidates, so refinement cannot discard the starting solution.
        left, right = areas[max(0,best_index-1)], areas[min(len(areas)-1,best_index+1)]
        for area in np.geomspace(left, right, 9):
            if not np.any(np.isclose(area, areas, rtol=1e-12, atol=0)):
                evaluate(float(area), ratio)
    best = min(trials, key=lambda row: row["voltage_loss"])
    with torch.no_grad():
        model.area_raw.fill_(best["area_raw"])
    if model.config.learn_prompt_ratio:
        model.set_prompt_ratio(best["prompt_ratio"])
    # Record the actual initialized model, including rounding at bounded maps.
    with torch.no_grad():
        actual_loss = float(np.mean([float(voltage_loss(
            model(*batch.inputs, radiation_profile=batch.radiation_profile).reshape(-1)
            * best["group_signs"][batch.shot.bias_v], batch, circuit)) for batch in batches]))
    return {
        "method": "Training-only local log-area refinement with optional prompt/delayed readout calibration",
        "fallback_sign": best["fallback"],
        "bias_groups": [{"bias_v":bias,"sign":best["group_signs"][bias],
                         "training_shots":[b.shot.shot_id for b in batches if b.shot.bias_v==bias]}
                        for bias in biases],
        "fitted_on_shots": [b.shot.shot_id for b in batches],
        "initial_area_cm2": float(model.area_cm2.detach()), "area_bounds_cm2": [low,high],
        "initial_prompt_ratio": float(model.prompt_ratio.detach()),
        "prompt_ratio_bounds": ([model.config.prompt_ratio_min,model.config.prompt_ratio_max]
                                if model.config.learn_prompt_ratio else [1.,1.]),
        "requested_prompt_ratio_grid": ratios,
        "initial_voltage_loss": actual_loss,
        "area_search": [{k:row[k] for k in ("area_cm2","prompt_ratio","voltage_loss")} for row in trials],
        "interpretation": "Effective output calibration fitted only on training voltage; not measured diode geometry. "
                          "Carrier equations, circuit and source-direction rule are unchanged.",
    }


def circuit_from_checkpoint(checkpoint):
    """Rebuild fixed circuit equations without any measurement or library file."""
    metadata = checkpoint.get('circuit_model')
    if metadata is None:
        raise ValueError("Checkpoint was trained in proxy mode; no training circuit is stored")
    options = {}
    if metadata.get('library_variant'):
        if metadata['library_variant'] != 'bounded_dfor_calibration':
            raise ValueError('Unsupported saved circuit-library variant')
        # These values are semantic-hash-bound to the checkpoint and its
        # frozen library copy, rather than reloaded from a mutable source file.
        options = {'library_parameters': metadata['library_parameters'],
                   'allow_calibrated_parameters': True}
    circuit = SMAJ400ACircuit(CircuitConfig.from_dict(metadata['config']), **options)
    if circuit.library_parameters != metadata['library_parameters']:
        raise ValueError("Saved circuit parameters differ from this solver implementation")
    return circuit

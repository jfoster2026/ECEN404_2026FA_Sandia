"""Fixed deterministic carrier/circuit model; no response fitting or neural network.

The finite-volume ADE, SciPy BDF solve, PCD processing, and native circuit laws
are extracted from the canonical research implementation without changing their
numerical expressions. The public predict functions never read diode responses.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import math
import warnings
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

try:
    from .data import Shot, load_profile
    from .circuit import CircuitConfig, SMAJ400ACircuit
except ImportError:
    from data import Shot, load_profile
    from circuit import CircuitConfig, SMAJ400ACircuit

ELEMENTARY_CHARGE_C = 1.602176634e-19


@dataclass(frozen=True)
class ModelConfig:
    # Each hidden layer has this many neurons; depth counts hidden layers.
    hidden: int = 24
    depth: int = 2
    # Legacy rounded pulse stays the default. PCD models require an explicit
    # immutable independent radiation profile for every forward/PDE call.
    radiation_input: str = "rounded"
    # Reference values make the network inputs/carrier field numerically manageable.
    # Normalized time is tau=t/time_scale_s; it does not move the measured trigger.
    time_scale_s: float = 1e-7
    dose_reference_rad_s: float = 1e9
    # L is the quasi-neutral slab length; W is the prompt collection-region width.
    # Geometry uses cm throughout so density in cm^-3 gives the correct current.
    length_cm: float = 1e-3
    depletion_width_cm: float = 1e-4
    area_initial_cm2: float = 1e-2
    area_min_cm2: float = 1e-6
    area_max_cm2: float = 1.0
    # Optional output calibration: area scales delayed collection; this ratio
    # independently scales prompt collection. These are effective fit parameters.
    learn_prompt_ratio: bool = False
    prompt_ratio_min: float = 0.1
    prompt_ratio_max: float = 10.0
    diffusion_n_cm2_s: float = 35.0
    diffusion_p_cm2_s: float = 12.0
    thermal_voltage_V: float = 0.02585
    majority_n_cm3: float = 1e15
    intrinsic_cm3: float = 1e10
    srh_tau_n_s: float = 2e-7
    srh_tau_p_s: float = 2e-7
    auger_n_cm6_s: float = 2.8e-31
    auger_p_cm6_s: float = 9.9e-32
    # Zero disables the optional interior drift term. This is not terminal bias/L.
    electric_field_V_cm: float = 0.0
    pulse_edge_s: float = 2e-9
    tail_time_s: float = 2e-7
    silicon_density_kg_cm3: float = 2.33e-3
    pair_creation_eV: float = 3.6

    def __post_init__(self) -> None:
        # Reject impossible settings before building tensors (e.g. a zero lifetime
        # would cause division by zero). These checks do not fit any parameter.
        positive = (
            "time_scale_s", "dose_reference_rad_s", "length_cm", "depletion_width_cm",
            "area_initial_cm2", "area_min_cm2", "area_max_cm2", "diffusion_n_cm2_s",
            "diffusion_p_cm2_s", "thermal_voltage_V", "majority_n_cm3", "intrinsic_cm3",
            "srh_tau_n_s", "srh_tau_p_s", "pulse_edge_s", "tail_time_s",
            "silicon_density_kg_cm3", "pair_creation_eV",
            "prompt_ratio_min", "prompt_ratio_max",
        )
        for name in positive:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"ModelConfig.{name} must be finite and positive; got {value}")
        for name in ("auger_n_cm6_s", "auger_p_cm6_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"ModelConfig.{name} must be finite and nonnegative")
        if not math.isfinite(self.electric_field_V_cm):
            raise ValueError("electric_field_V_cm must be finite")
        if abs(self.electric_field_V_cm) > 100:
            raise ValueError("This low-field effective ADE requires |electric_field_V_cm| <= 100")
        if not self.area_min_cm2 < self.area_initial_cm2 < self.area_max_cm2:
            raise ValueError("Require area_min_cm2 < area_initial_cm2 < area_max_cm2")
        if not isinstance(self.learn_prompt_ratio, bool):
            raise ValueError("learn_prompt_ratio must be a boolean")
        if not self.prompt_ratio_min < 1.0 < self.prompt_ratio_max:
            raise ValueError("Require prompt_ratio_min < 1 < prompt_ratio_max")
        if self.hidden < 1 or self.depth < 1:
            raise ValueError("hidden and depth must be positive integers")
        if self.radiation_input not in ("rounded", "pcd"):
            raise ValueError("radiation_input must be rounded or pcd")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        return cls(**values)

    @property
    def generation_per_rad_cm3(self) -> float:
        # 1 rad = 0.01 J/kg; eV to J uses elementary charge.
        # Deposited energy per cm^3 / energy per pair = pairs/(cm^3 rad).
        # This assumes the supplied dose is calibrated for silicon: rad(Si).
        return 0.01 * self.silicon_density_kg_cm3 / (self.pair_creation_eV * ELEMENTARY_CHARGE_C)

    @property
    def carrier_scale_cm3(self) -> float:
        # Reference generation rate times reference duration gives density (cm^-3).
        # It is a numerical scale, not a carrier-density measurement or fitted peak.
        return self.generation_per_rad_cm3 * self.dose_reference_rad_s * self.time_scale_s


@dataclass(frozen=True)
class SolverConfig:
    cells: int = 80
    rtol: float = 1e-7
    atol: float = 1e-10
    pulse: str = "rectangular"

    def __post_init__(self):
        if isinstance(self.cells, bool) or not isinstance(self.cells, int) or self.cells < 8:
            raise ValueError("Use at least eight finite-volume cells")
        if not np.isfinite([self.rtol, self.atol]).all() or min(self.rtol, self.atol) <= 0:
            raise ValueError("Solver tolerances must be positive and finite")
        if self.pulse not in ("rectangular", "pinn"):
            raise ValueError("Pulse must be rectangular or pinn (original rounded edges)")


def _radiation_profile(values):
    """Validate an independent normalized PWL input starting at the trigger."""
    time, fraction = (np.asarray(v, dtype=float) for v in values)
    if (time.ndim != 1 or len(time) < 2 or fraction.shape != time.shape
            or not np.isfinite(time).all() or not np.isfinite(fraction).all()
            or time[0] != 0 or np.any(np.diff(time) <= 0)
            or np.any((fraction < 0) | (fraction > 1))):
        raise ValueError("Radiation profile needs increasing time from zero and fractions in [0, 1]")
    return time.copy(), fraction.copy()


def _profile_integral(time, fraction, end):
    """Exact integral of the prescribed PWL fraction through a requested time."""
    stop = min(max(0., end), float(time[-1]))
    if stop == 0:
        return 0.
    keep = time < stop
    knots = np.r_[time[keep], stop]
    values = np.r_[fraction[keep], np.interp(stop, time, fraction)]
    return float(np.sum(np.diff(knots)*(values[:-1]+values[1:])/2))


class CarrierSolver:
    def __init__(self, model=None, solver=None):
        self.model = model or ModelConfig()
        self.solver = solver or SolverConfig()

    def coefficients(self, excess):
        """Independent NumPy implementation of the existing ADE coefficients."""
        c = self.model
        u = np.asarray(excess, dtype=float)
        n0, p0 = c.majority_n_cm3, c.intrinsic_cm3**2 / c.majority_n_cm3
        n, p = n0 + u, p0 + u
        dn, dp = c.diffusion_n_cm2_s, c.diffusion_p_cm2_s
        diffusion = dn * dp * (n + p) / (dn*n + dp*p)
        mn, mp = dn/c.thermal_voltage_V, dp/c.thermal_voltage_V
        velocity = mn*mp*(n0-p0)/(mn*n+mp*p)*c.electric_field_V_cm
        srh = u*(n0+p0+u)/(c.srh_tau_p_s*(n+c.intrinsic_cm3)
                              + c.srh_tau_n_s*(p+c.intrinsic_cm3))
        auger = (c.auger_n_cm6_s*n+c.auger_p_cm6_s*p)*(n0+p0+u)*u
        return diffusion, velocity, srh+auger

    def diffusion_primitive(self, excess):
        """Integral of D(u) du; its face differences conserve nonlinear flux."""
        c = self.model
        n0, p0 = c.majority_n_cm3, c.intrinsic_cm3**2/c.majority_n_cm3
        dn, dp = c.diffusion_n_cm2_s, c.diffusion_p_cm2_s
        a, b = dn*n0+dp*p0, dn+dp
        limit = 2*dn*dp/b
        coefficient = dn*dp*((n0+p0)-2*a/b)/b
        u = np.asarray(excess, dtype=float)
        return limit*u + coefficient*np.log1p(b*u/a)

    def pulse_fraction(self, time, exposure):
        t = np.asarray(time, dtype=float)
        inside = (t > 0) & (t < exposure)
        if self.solver.pulse == "rectangular":
            return inside.astype(float)
        edge = min(self.model.pulse_edge_s, exposure/4)
        left, right = np.clip(t/edge, 0, 1), np.clip((exposure-t)/edge, 0, 1)
        return inside * left**2*(3-2*left) * right**2*(3-2*right)

    def _faces(self, density):
        dx = self.model.length_cm/self.solver.cells
        primitive = self.diffusion_primitive(density)
        flux = np.empty(len(density)+1)
        flux[0], flux[-1] = -primitive[0]/(dx/2), primitive[-1]/(dx/2)
        flux[1:-1] = -np.diff(primitive)/dx
        if self.model.electric_field_V_cm:
            velocity = self.coefficients((density[:-1]+density[1:])/2)[1]
            flux[1:-1] += velocity*np.where(velocity >= 0, density[:-1], density[1:])
        return flux

    def solve(self, time_s, *, dose_rate_rad_s, exposure_s, area_cm2, current_sign=-1.,
              radiation_profile=None):
        """Predict current; conditions/grid only, with zero pre-trigger state.

        Area and source direction are explicit inputs, never inferred here.
        Two extra ODE states integrate collected and recombined carriers to
        verify the generation = storage + collection + recombination balance.
        Optional radiation_profile=(times, fractions) supplies independently
        measured radiation, not diode response. Its support overrides the
        rectangular/rounded forcing duration; exposure remains the known FWHM
        controlling numerical step size. Outside the profile, generation is zero.
        """
        t = np.asarray(time_s, dtype=float)
        parameters = [dose_rate_rad_s, exposure_s, area_cm2]
        if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
                or np.any(np.diff(t) <= 0)):
            raise ValueError("Time must be finite, sorted and distinct")
        if (not np.isfinite(parameters).all() or dose_rate_rad_s < 0
                or exposure_s <= 0 or area_cm2 <= 0 or current_sign not in (-1., 1.)):
            raise ValueError("Invalid known source conditions, area or direction")
        c, n = self.model, self.solver.cells
        scale, ts, dx = c.carrier_scale_cm3, c.time_scale_s, c.length_cm/n
        generation = c.generation_per_rad_cm3*dose_rate_rad_s
        profile = None if radiation_profile is None else _radiation_profile(radiation_profile)
        support_end = exposure_s if profile is None else float(profile[0][-1])
        states = np.zeros((n+2, len(t)))
        sparsity = lil_matrix((n+2, n+2), dtype=int)
        for i in range(n):
            sparsity[i, max(0, i-1):min(n, i+2)] = 1
        sparsity[n:, :n] = 1
        evaluations = 0

        def integrate(start, end, initial, irradiated):
            nonlocal evaluations
            def rhs(tau, y):
                density = np.maximum(y[:n], 0)*scale
                faces = self._faces(density)
                loss = self.coefficients(density)[2]
                # Segmenting exactly at exposure avoids stepping over a jump.
                if profile is None:
                    fraction = (1. if self.solver.pulse == "rectangular" else
                                float(self.pulse_fraction(tau*ts, exposure_s))) if irradiated else 0.
                else:
                    fraction = float(np.interp(tau*ts, *profile, left=0., right=0.)) if irradiated else 0.
                cell_rhs = generation*fraction-loss-np.diff(faces)/dx
                outward = (faces[-1]-faces[0])/c.length_cm
                return ts/scale*np.r_[cell_rhs, outward, np.mean(loss)]
            result = solve_ivp(rhs, (start/ts, end/ts), initial, method="BDF",
                rtol=self.solver.rtol, atol=self.solver.atol,
                max_step=(min(exposure_s/8, c.pulse_edge_s/2)/ts
                          if irradiated else np.inf),
                dense_output=True, jac_sparsity=sparsity.tocsr())
            evaluations += result.nfev
            if not result.success:
                raise RuntimeError(f"Carrier solve failed: {result.message}")
            selected = (t > start) & (t <= end)
            if selected.any():
                states[:, selected] = result.sol(t[selected]/ts)
            return result.y[:, -1]

        end = max(0., float(t[-1]))
        initial = np.zeros(n+2)
        if end > 0 and dose_rate_rad_s > 0:
            initial = integrate(0., min(end, support_end), initial, True)
            if end > support_end:
                initial = integrate(support_end, end, initial, False)
        density = np.maximum(states[:n], 0)*scale
        outward = np.array([self._faces(row)[-1]-self._faces(row)[0]
                            for row in density.T])
        factor = ELEMENTARY_CHARGE_C*area_cm2*current_sign
        if profile is None:
            fraction = self.pulse_fraction(t, exposure_s)
        else:
            fraction = np.interp(t, *profile, left=0., right=0.)
            fraction = fraction*((t > 0.) & (t < support_end))
        prompt = factor*c.depletion_width_cm*generation*fraction
        delayed = factor*outward
        duration = min(end, exposure_s)
        if self.solver.pulse == "pinn":
            # Final audit is exact only once the entire rounded pulse has ended.
            edge = min(c.pulse_edge_s, exposure_s/4)
            duration = exposure_s-edge if end >= exposure_s else None
        if profile is not None:
            duration = _profile_integral(*profile, end)
        generated = None if duration is None else generation*duration/scale
        balance = (None if generated is None or generated == 0 else
                   float(abs(np.mean(initial[:n])+initial[n]+initial[n+1]-generated)/generated))
        return {"time_s": t, "current_a": prompt+delayed,
            "prompt_a": prompt, "delayed_a": delayed,
            "audit": {"solver": "conservative finite volume + SciPy BDF",
                "settings": asdict(self.solver), "rhs_evaluations": evaluations,
                "minimum_normalized_density": float(states[:n].min()),
                "carrier_balance_relative_error": balance,
                "radiation_input": "independent normalized PWL profile" if profile is not None else self.solver.pulse,
                "radiation_support_end_s": float(support_end),
                "generation_integral_fraction_s": None if duration is None else float(duration),
                "area_cm2": float(area_cm2), "current_sign": float(current_sign),
                "tail_time_note": "PINN tail_time_s is an NN envelope, not an extra ADE loss; numerical decay follows transport and recombination."}}


def calculate(time_s, current_magnitude_a, *, load_ohm, bias_v):
    """Return scope voltage and audit for a known nonnegative K-to-A source.

    The library coordinate is u = V_anode - V_cathode.
    Zero bias: the anode is grounded and the cathode is observed, so V_scope=-u.
    Reverse bias: an ideal cathode supply holds +B=-bias_v; the anode is
    observed across R to ground, so V_scope=u+B=u-bias_v.

    In both cases the physical radiation source flows cathode to anode. It
    enters the existing u-coordinate solver with positive sign. The zero-bias
    result is NOT obtained by merely flipping the old negative-source output;
    positive source must be solved first so the diode conducts in the correct
    direction. Signed metadata bias is zero or negative (reverse bias).

    Time/current are the complete requested integration grid; the existing
    implicit solver does not add internal timesteps. The first current must
    be zero for initialization at the known no-radiation DC operating point.
    """
    time = np.asarray(time_s, dtype=np.float64)
    current = np.asarray(current_magnitude_a, dtype=np.float64)
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)):
        raise ValueError('Time must be a finite, strictly increasing vector')
    if (current.shape != time.shape or not np.isfinite(current).all()
            or np.any(current < 0) or current[0] != 0):
        raise ValueError('Use a finite nonnegative K-to-A current, aligned with time and initially zero')
    load, bias = float(load_ohm), float(bias_v)
    if not np.isfinite([load, bias]).all() or load <= 0 or bias > 0:
        raise ValueError('Load must be positive; signed reverse bias must be nonpositive')

    circuit = SMAJ400ACircuit(CircuitConfig(measurement_mode='diode-node'),
                             library_path=Path(__file__).with_name('3Diodes.lib'))
    with torch.no_grad():
        terminal, state = circuit.simulate(time, current, load_ohm=load,
                                           bias_v=bias, return_state=True)
    u = terminal.numpy()
    zero_bias = bias == 0.
    voltage = -u if zero_bias else u-bias
    diode_current = state['diode_current_a'].numpy()
    # Native-coordinate charge balance is also a direct circuit-level check.
    residual = current-(u-bias)/load-diode_current
    audit = {
        'model': 'Reported electrode mapping with existing SMAJ400A diode laws',
        'load_ohm': load, 'signed_metadata_bias_v': bias,
        'source_direction': 'Nonnegative radiation current from cathode to anode',
        'solver_source_sign': 1,
        'native_coordinate': 'u = anode voltage minus cathode voltage',
        'measurement': 'cathode-to-ground' if zero_bias else 'anode-to-ground',
        'grounded_electrode': 'anode' if zero_bias else None,
        'ideal_cathode_voltage_v': None if zero_bias else -bias,
        'observation_equation': 'V_scope = -u' if zero_bias else 'V_scope = u - bias_v',
        'initial_scope_voltage_v': float(voltage[0]),
        'native_junction_min_v': float(state['junction_voltage_v'].min()),
        'native_junction_max_v': float(state['junction_voltage_v'].max()),
        'scope_voltage_min_v': float(voltage.min()),
        'scope_voltage_max_v': float(voltage.max()),
        'max_kcl_residual_a': float(np.max(abs(residual))),
        'xyce_used': False, 'fitted_parameters': 0,
        'library_sha256': circuit.library_sha256,
        'circuit': circuit.provenance(),
        'limitations': [
            'No cable delay, distributed impedance, loss, or reflections',
            'Scope termination treated as a pure resistor without input capacitance',
            'Reverse-bias cathode supply ideal; reported 1 kOhm/1.45 uF network omitted',
            'Carrier current prescribed independently of circuit voltage',
            'Uses supplied grid and existing backward-Euler integration; convergence must be checked',
            'Known setup convention is a control, not proof of waveform agreement',
        ],
    }
    return voltage, audit


FIXED_AREA_CM2 = float(np.sqrt(1e-7))


GRID_POLICY = ('Uniform physical-time grid from -0.2 to 1 us, augmented with every exact '
               'independent PCD knot inside the domain; only roundoff-near uniform knots '
               'are removed (32 machine epsilons times domain span). No response alignment.')


@dataclass(frozen=True)
class ReadoutConfig:
    cells: int = 80
    step_ns: float = .25
    area_cm2: float = FIXED_AREA_CM2

    def __post_init__(self):
        SolverConfig(cells=self.cells)
        if not np.isfinite(self.step_ns) or not 0 < self.step_ns <= 1:
            raise ValueError('Circuit step must be positive and no larger than 1 ns')
        if not np.isfinite(self.area_cm2) or self.area_cm2 <= 0:
            raise ValueError('Fixed area must be positive and finite')


def input_integration_grid(profile, step_ns):
    """Resolve PWL slope changes exactly without roundoff-sized circuit steps.

    Keep PCD timestamps unchanged. A nearby uniform timestamp is expendable;
    independent input knots and the fixed domain endpoints are not moved.
    """
    if not np.isfinite(step_ns) or not 0 < step_ns <= 1:
        raise ValueError('Circuit step must be positive and no larger than 1 ns')
    origin = float(profile['time_origin_s'])
    internal = np.asarray(profile['time_s'], dtype=float)
    if (internal.ndim != 1 or len(internal) < 2 or not np.isfinite(internal).all()
            or not np.isfinite(origin) or np.any(np.diff(internal) <= 0)):
        raise ValueError('PCD knots must be finite and strictly increasing')
    uniform = np.linspace(-.2e-6, 1e-6, int(np.ceil(1200/step_ns))+1)
    knots = internal+origin
    knots = knots[(knots > uniform[0]) & (knots < uniform[-1])]
    keep = np.ones(len(uniform), dtype=bool)
    if len(knots):
        tolerance = 32*np.finfo(float).eps*(uniform[-1]-uniform[0])
        position = np.searchsorted(knots, uniform)
        distance = np.minimum(abs(uniform-knots[np.maximum(position-1, 0)]),
                              abs(uniform-knots[np.minimum(position, len(knots)-1)]))
        keep = distance > tolerance
        keep[[0, -1]] = True
    grid = np.sort(np.r_[knots, uniform[keep]])
    if np.any(np.diff(grid) <= 0) or np.any(np.diff(grid-origin) <= 0):
        raise ValueError('PCD knots collapse at floating-point time resolution')
    return grid


def current_components(shot, config=None):
    """Read independent PCD only and solve carriers once at the fixed area."""
    config = config or ReadoutConfig()
    profile = load_profile(shot)
    time = input_integration_grid(profile, config.step_ns)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always', RuntimeWarning)
        carrier = CarrierSolver(ModelConfig(), SolverConfig(cells=config.cells, pulse='pinn')).solve(
            time-profile['time_origin_s'], dose_rate_rad_s=shot.dose_rate_rad_s,
            exposure_s=shot.exposure_s, area_cm2=config.area_cm2, current_sign=1.,
            radiation_profile=(profile['time_s'], profile['fraction']))
    balance = carrier['audit']['carrier_balance_relative_error']
    if balance is None or not np.isfinite(balance) or balance > 1e-4:
        raise RuntimeError(f'{shot.shot_id}: carrier balance failed: {balance}')
    if any(not np.isfinite(carrier[key]).all() or np.any(carrier[key] < 0)
           for key in ('prompt_a', 'delayed_a')):
        raise RuntimeError(f'{shot.shot_id}: invalid carrier current')
    carrier['audit']['solver_warnings'] = sorted({str(w.message) for w in captured})
    carrier['audit']['integration_grid'] = dict(policy=GRID_POLICY, points=len(time),
        requested_step_ns=config.step_ns, maximum_step_s=float(np.max(np.diff(time))),
        minimum_step_s=float(np.min(np.diff(time))))
    return dict(time_s=time, prompt_a=carrier['prompt_a'], delayed_a=carrier['delayed_a'],
                area_cm2=config.area_cm2, profile=profile, carrier_audit=carrier['audit'])


AREA_CM2 = float(np.sqrt(1e-7))


@dataclass(frozen=True)
class GeneratorConfig:
    count: int = 200
    seed: int = 1729
    points: int = 6001
    area_cm2: float = AREA_CM2
    end_us: float = 12.
    step_ns: float = .5
    cells: int = 80

    def __post_init__(self):
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 4 or self.count % 4:
            raise ValueError('Count must be a positive multiple of four (balanced loads and biases)')
        if isinstance(self.points, bool) or not isinstance(self.points, int) or self.points < 100:
            raise ValueError('Use at least 100 output points')
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError('Seed must be a nonnegative integer')
        if (not np.isfinite([self.area_cm2, self.end_us, self.step_ns]).all()
                or self.area_cm2 <= 0 or not 1 <= self.end_us <= 20
                or not 0 < self.step_ns <= 1):
            raise ValueError('Require positive area, end 1–20 µs and integration step 0–1 ns')
        SolverConfig(cells=self.cells)


def gaussian_profile(exposure_s):
    """Gaussian at t=0 with declared FWHM; truncate negligible ±3-FWHM tails."""
    phase = np.linspace(-3., 3., 601)
    fraction = np.exp(-4*np.log(2)*phase**2)
    fraction[[0, -1]] = 0.
    origin = -3*float(exposure_s)
    return (phase*exposure_s-origin, fraction), origin


def integration_grid(config, output_time, *, refine=1):
    start, stop = float(output_time[0]), float(output_time[-1])
    transition = min(1e-6, stop)
    early = np.linspace(start, transition,
                        int(np.ceil((transition-start)/(config.step_ns*1e-9/refine)))+1)
    late = np.linspace(transition, stop,
                       int(np.ceil((stop-transition)/(config.step_ns*10e-9/refine)))+1)
    # Preserve exact output knots while removing roundoff-near internal copies.
    # Otherwise shifting to the radiation origin can collapse adjacent times.
    internal = np.unique(np.r_[early, late])
    internal = internal[np.r_[True, np.diff(internal) > 1e-18]]
    position = np.searchsorted(output_time, internal)
    left = output_time[np.maximum(0, position-1)]
    right = output_time[np.minimum(len(output_time)-1, position)]
    distant = np.minimum(abs(internal-left), abs(internal-right)) > 1e-18
    return np.sort(np.r_[internal[distant], output_time])


def _frozen(values):
    array = np.asarray(values, dtype=np.float64).copy()
    array.setflags(write=False)
    return array


def predict(shot: Shot, config: ReadoutConfig | None = None):
    """Predict one recorded-PCD shot without reading its response.

    The fixed domain is -0.2 to 1 microsecond relative to the metadata trigger.
    Return immutable time_s/voltage_v/current_a arrays and input-only audits.
    No fit, alignment, polarity selection, smoothing or clipping uses voltage.
    """
    config = config or ReadoutConfig()
    parts = current_components(shot, config)
    current = parts['delayed_a'] + parts['prompt_a']
    voltage, circuit_audit = calculate(parts['time_s'], current,
                                      load_ohm=shot.load_ohm, bias_v=shot.bias_v)
    if not np.isfinite(voltage).all() or circuit_audit['max_kcl_residual_a'] > 1e-8:
        raise RuntimeError('Nonfinite voltage or excessive circuit current-balance residual')
    return dict(time_s=_frozen(parts['time_s']), voltage_v=_frozen(voltage),
                current_a=_frozen(current),
                input_provenance=parts['profile']['audit'],
                carrier_audit=parts['carrier_audit'], circuit_audit=circuit_audit,
                config=asdict(config), fitted_parameters=0,
                radiation_input='independent recorded PCD',
                measurement_used_for_prediction=False)


def predict_conditions(*, dose_rate_rad_s, exposure_s, bias_v, load_ohm,
                       points=6001, end_us=12., step_ns=.5, cells=80,
                       area_cm2=FIXED_AREA_CM2):
    """Predict a declared Gaussian-input scenario from known conditions only.

    These Gaussian inputs match the included synthetic-bank convention, and
    differ from a recorded-PCD experimental prediction. Bias is signed: zero
    or negative for reverse bias. Dose is rad(Si)/s; FWHM exposure is seconds.
    """
    parameters = np.asarray([dose_rate_rad_s, exposure_s, bias_v, load_ohm], dtype=float)
    if (not np.isfinite(parameters).all() or dose_rate_rad_s <= 0 or exposure_s <= 0
            or bias_v > 0 or load_ohm <= 0):
        raise ValueError('Require positive dose, FWHM and load; reverse bias is zero or negative')
    config = GeneratorConfig(points=points, end_us=end_us, step_ns=step_ns,
                             cells=cells, area_cm2=area_cm2)
    output_time = np.linspace(-.2e-6, config.end_us*1e-6, config.points)
    grid = integration_grid(config, output_time)
    profile, origin = gaussian_profile(exposure_s)
    if grid[0] >= origin:
        raise ValueError('FWHM must be below 66.7 ns for this -0.2 us leading domain')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always', RuntimeWarning)
        carrier = CarrierSolver(ModelConfig(), SolverConfig(cells=cells)).solve(
            grid-origin, dose_rate_rad_s=dose_rate_rad_s, exposure_s=exposure_s,
            area_cm2=area_cm2, current_sign=1., radiation_profile=profile)
    carrier['audit']['solver_warnings'] = sorted({str(w.message) for w in captured})
    balance = carrier['audit']['carrier_balance_relative_error']
    if balance is None or not np.isfinite(balance) or balance > 1e-4:
        raise RuntimeError(f'Carrier-balance check failed: {balance}')
    voltage, circuit_audit = calculate(grid, carrier['current_a'], load_ohm=load_ohm, bias_v=bias_v)
    positions = np.searchsorted(grid, output_time)
    dose = dose_rate_rad_s*np.interp(output_time-origin, *profile, left=0., right=0.)
    if not np.isfinite(voltage).all() or circuit_audit['max_kcl_residual_a'] > 1e-8:
        raise RuntimeError('Nonfinite voltage or excessive circuit current-balance residual')
    return dict(time_s=_frozen(output_time), voltage_v=_frozen(voltage[positions]),
                current_a=_frozen(carrier['current_a'][positions]),
                radiation_dose_rate_rad_s=_frozen(dose),
                input_provenance=dict(dose_rate_rad_s=float(dose_rate_rad_s),
                    exposure_s=float(exposure_s), bias_v=float(bias_v), load_ohm=float(load_ohm),
                    origin_s=float(origin), time_reference='Gaussian radiation peak at zero'),
                carrier_audit=carrier['audit'], circuit_audit=circuit_audit,
                config=asdict(config), fitted_parameters=0,
                radiation_input='hypothetical Gaussian', measurement_used_for_prediction=False)

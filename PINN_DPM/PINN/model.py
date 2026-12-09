"""Carrier network and independent radiation input, in physical units."""
from __future__ import annotations

"""Immutable, serialized radiation input with differentiable PWL evaluation.

Times in saved profiles start at zero internally. Query times use the original
physical detector axis: display_time = internal_time + time_origin_s. The
profile is an independent experimental input, never a fitted diode response.
"""

from dataclasses import dataclass
import json
import math
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True, init=False)
class RadiationProfile:
    """Fixed PCD fractions; immutable tuples avoid shared mutable tensor state.

    ``fraction(t)`` is dimensionless. ``cumulative(t)`` is its exact time
    integral in seconds from the profile origin, and saturates after the end.
    PWL time derivatives exist within each segment; knot derivatives use the
    right segment. ADE requires a first time derivative, not a second one.
    """
    _times: tuple[float, ...]
    _fractions: tuple[float, ...]
    _integrals: tuple[float, ...]
    _audit_json: str
    origin_s: float

    def __init__(self, time_s, fraction, time_origin_s=0., audit=None):
        try:
            times = tuple(float(v) for v in time_s)
            fractions = tuple(float(v) for v in fraction)
            origin = float(time_origin_s)
        except (TypeError, ValueError) as exc:
            raise ValueError('Radiation profile times and fractions must be one-dimensional numbers') from exc
        if (len(times) < 2 or len(fractions) != len(times)
                or not all(math.isfinite(v) for v in (*times, *fractions, origin))
                or times[0] != 0. or any(b <= a for a, b in zip(times, times[1:]))
                or any(v < 0. or v > 1. for v in fractions)):
            raise ValueError('Require increasing profile times from zero and finite fractions in [0, 1]')
        if fractions[0] != 0. or fractions[-1] != 0.:
            raise ValueError('Radiation profile endpoints must be zero to avoid artificial source jumps')
        if not isinstance(audit, (dict, type(None))):
            raise ValueError('Radiation profile audit must be a JSON object')
        audit_json = json.dumps(audit or {}, sort_keys=True, allow_nan=False)
        integrals = [0.]
        for left, right, a, b in zip(times, times[1:], fractions, fractions[1:]):
            integrals.append(integrals[-1]+(right-left)*(a+b)/2)
        object.__setattr__(self, '_times', times)
        object.__setattr__(self, '_fractions', fractions)
        object.__setattr__(self, '_integrals', tuple(integrals))
        object.__setattr__(self, '_audit_json', audit_json)
        object.__setattr__(self, 'origin_s', origin)

    @property
    def end_s(self) -> float:
        return self.origin_s+self._times[-1]

    @property
    def duration_s(self) -> float:
        return self._times[-1]

    @property
    def total_integral_s(self) -> float:
        return self._integrals[-1]

    @property
    def audit(self) -> dict[str, Any]:
        # Return a new object so callers cannot mutate this profile's provenance.
        return json.loads(self._audit_json)

    def _segment(self, time_s: Tensor):
        if not isinstance(time_s, Tensor) or not time_s.is_floating_point():
            raise TypeError('Profile evaluation requires a floating Torch time tensor')
        times = torch.tensor(self._times, dtype=time_s.dtype, device=time_s.device)
        fractions = torch.tensor(self._fractions, dtype=time_s.dtype, device=time_s.device)
        query = time_s-self.origin_s
        # searchsorted selects a segment; the interpolation below retains the
        # gradient through query time. The profile knots themselves are fixed.
        index = (torch.searchsorted(times, query.contiguous(), right=True)-1).clamp(0, len(times)-2)
        elapsed = query-times[index]
        slope = (fractions[index+1]-fractions[index])/(times[index+1]-times[index])
        return query, index, elapsed, fractions[index], slope

    def fraction(self, time_s: Tensor) -> Tensor:
        query, _, elapsed, left, slope = self._segment(time_s)
        values = left+slope*elapsed
        inside = (query > 0.) & (query < self.duration_s)
        return torch.where(inside, values, torch.zeros_like(time_s))

    def cumulative(self, time_s: Tensor) -> Tensor:
        query, index, elapsed, left, slope = self._segment(time_s)
        integrals = torch.tensor(self._integrals, dtype=time_s.dtype, device=time_s.device)
        values = integrals[index]+left*elapsed+.5*slope*elapsed.square()
        return torch.where(query <= 0., torch.zeros_like(time_s),
                           torch.where(query >= self.duration_s,
                                       torch.full_like(time_s, self.total_integral_s), values))

    def to_dict(self) -> dict[str, Any]:
        return {'schema_version': 1, 'kind': 'independent_pcd_pwl',
                'time_s': list(self._times), 'fraction': list(self._fractions),
                'time_origin_s': self.origin_s, 'audit': self.audit}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> 'RadiationProfile':
        if not isinstance(values, dict):
            raise ValueError('Radiation profile snapshot must be an object')
        if values.get('schema_version', 1) != 1 or values.get('kind', 'independent_pcd_pwl') != 'independent_pcd_pwl':
            raise ValueError('Unsupported radiation profile snapshot')
        return cls(values['time_s'], values['fraction'], values['time_origin_s'], values.get('audit'))

"""Nonlinear, dimensionally explicit excess-carrier ADE (cm, s, A).

All device dimensions and transport constants are effective priors, not measured
SMAJ400A properties. Feature scaling and current polarity belong to the training
pipeline. See docs/PHYSICS.md for the equations and limitations.
"""

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# Multiplying a collected-pair rate (pairs/s) by q gives current in amperes.
ELEMENTARY_CHARGE_C = 1.602176634e-19


# These are fixed settings for one model, not variables adjusted by the optimizer.
# Values describe an effective silicon slab; they are not measured SMAJ400A die
# dimensions or an identified doping profile. Only NN weights/biases and area_raw
# below are trainable. The pipeline can select the config from training data first.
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


def _column(value: Tensor) -> Tensor:
    # One row per space/time sample. A scalar quantity is (N,1), which avoids
    # accidental (N,N) broadcasting when multiplying it by another column.
    if value.ndim == 1:
        return value[:, None]
    if value.ndim != 2 or value.shape[1] != 1:
        raise ValueError(f"Expected a tensor of shape (N,) or (N,1); got {tuple(value.shape)}")
    return value


def _grad(value: Tensor, coordinate: Tensor) -> Tensor:
    # Ask PyTorch for a derivative with respect to x or t, not a finite difference.
    # Summing output derivatives gives each row's own derivative because this
    # network processes rows independently. create_graph keeps that derivative
    # differentiable: we need second spatial derivatives and loss.backward()
    # must also update weights through the derivative calculations.
    return torch.autograd.grad(value, coordinate, torch.ones_like(value),
                               create_graph=True, retain_graph=True)[0]


def _smoothstep(value: Tensor) -> Tensor:
    # A ramp from 0 to 1 with zero slope at each end softens the pulse edges.
    z = value.clamp(0.0, 1.0)
    return z.square() * (3.0 - 2.0 * z)


class RadiationPINN(nn.Module):
    """One carrier field with exact pre-trigger/absorbing-boundary conditions.

    t_s: physical seconds relative to independent trigger; xi: x/length_cm.
    features: (N, feature_dim), externally standardized on training shots only.
    dose_rate: rad(Si)/s; exposure_s: seconds. Current is positive A before the
    externally saved instrumentation/current-source sign convention is applied.
    """

    def __init__(self, config: ModelConfig | None = None, feature_dim: int = 4):
        super().__init__()
        self.config = config or ModelConfig()
        self.feature_dim = feature_dim
        layers: list[nn.Module] = []
        # Each row enters as [2*xi-1, tau, standardized experiment features].
        # xi=x/L is position across the slab; tau=t/time_scale_s is time.
        # Thus an (N, feature_dim+2) input becomes an (N,1) carrier-shape output.
        width = feature_dim + 2 + (2 if self.config.radiation_input == "pcd" else 0)
        for _ in range(self.config.depth):
            layers.extend((nn.Linear(width, self.config.hidden), nn.Tanh()))
            width = self.config.hidden
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        # Start the weights at a reasonable scale to help gradients propagate.
        # Tanh is smooth, so spatial and time derivatives can be taken by autograd.
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        c = self.config
        # Convert the requested initial area into the unconstrained parameter
        # optimized by PyTorch. Area is an effective amplitude parameter; a fitted
        # value does not establish the actual die area.
        fraction = math.log(c.area_initial_cm2 / c.area_min_cm2) / math.log(c.area_max_cm2 / c.area_min_cm2)
        self.area_raw = nn.Parameter(torch.tensor(math.log(fraction / (1.0 - fraction))))
        # No extra state entry in the default model: old checkpoints load strictly.
        if c.learn_prompt_ratio:
            fraction = math.log(1.0 / c.prompt_ratio_min) / math.log(c.prompt_ratio_max / c.prompt_ratio_min)
            self.prompt_ratio_raw = nn.Parameter(torch.tensor(math.log(fraction / (1.0 - fraction))))

    @property
    def area_cm2(self) -> Tensor:
        c = self.config
        # Sigmoid maps any area_raw to 0..1; the exponential maps that fraction
        # across the allowed area range on a logarithmic scale. Training can change
        # the area without making it negative or letting it exceed the bounds.
        return c.area_min_cm2 * torch.exp(math.log(c.area_max_cm2 / c.area_min_cm2) * self.area_raw.sigmoid())

    @property
    def prompt_ratio(self) -> Tensor:
        """Bounded prompt-to-delayed readout multiplier; unity in the original model."""
        if not self.config.learn_prompt_ratio:
            return self.area_raw.new_tensor(1.0)
        c = self.config
        return c.prompt_ratio_min * torch.exp(
            math.log(c.prompt_ratio_max / c.prompt_ratio_min) * self.prompt_ratio_raw.sigmoid())

    def set_prompt_ratio(self, ratio: float) -> None:
        """Initialize a declared ratio without changing the carrier equation."""
        c = self.config
        if not c.learn_prompt_ratio:
            raise ValueError("Prompt-ratio calibration is not enabled")
        if not math.isfinite(ratio) or not c.prompt_ratio_min <= ratio <= c.prompt_ratio_max:
            raise ValueError("Prompt ratio must stay within its declared bounds")
        fraction = math.log(ratio / c.prompt_ratio_min) / math.log(c.prompt_ratio_max / c.prompt_ratio_min)
        fraction = min(max(fraction, .001), .999)
        with torch.no_grad():
            self.prompt_ratio_raw.fill_(math.log(fraction / (1.0 - fraction)))

    def _profile(self, radiation_profile):
        if self.config.radiation_input == "pcd":
            if not isinstance(radiation_profile, RadiationProfile):
                raise ValueError("PCD model requires an explicit immutable RadiationProfile")
            return radiation_profile
        if radiation_profile is not None:
            raise ValueError("Rounded-input model does not accept a radiation profile")
        return None

    def generation(self, t_s: Tensor, dose_rate: Tensor, exposure_s: Tensor, *,
                   radiation_profile: RadiationProfile | None = None) -> Tensor:
        t_s, dose_rate, exposure_s = map(_column, (t_s, dose_rate, exposure_s))
        profile = self._profile(radiation_profile)
        if profile is not None:
            # Independent PCD shape changes physical generation, not just the
            # network features. Query times retain the detector's physical axis.
            valid = (dose_rate > 0) & (exposure_s > 0)
            rate = self.config.generation_per_rad_cm3*dose_rate.clamp_min(0)*profile.fraction(t_s)
            return torch.where(valid, rate, torch.zeros_like(t_s))
        # G(t) is a volume generation rate, in electron-hole pairs/(cm^3 s).
        # Dose rate sets the plateau; known exposure sets the pulse duration.
        # Rounded edges reduce the pulse's integrated dose relative to a rectangle.
        edge = torch.minimum(torch.full_like(exposure_s, self.config.pulse_edge_s), exposure_s.clamp_min(0) / 4)
        safe_edge = edge.clamp_min(torch.finfo(t_s.dtype).tiny)
        pulse = _smoothstep(t_s / safe_edge) * _smoothstep((exposure_s - t_s) / safe_edge)
        # This exact mask makes generation zero before the trigger and after
        # exposure; a neural network does not have to learn those zeros.
        valid = (t_s > 0) & (t_s < exposure_s) & (dose_rate > 0) & (exposure_s > 0)
        return torch.where(valid, self.config.generation_per_rad_cm3 * dose_rate.clamp_min(0) * pulse, torch.zeros_like(t_s))

    def fields(self, xi: Tensor, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor, *,
               radiation_profile: RadiationProfile | None = None) -> Tensor:
        xi, t_s, dose_rate, exposure_s = map(_column, (xi, t_s, dose_rate, exposure_s))
        if features.ndim != 2 or features.shape != (len(t_s), self.feature_dim):
            raise ValueError(f"features must have shape ({len(t_s)}, {self.feature_dim})")
        c = self.config
        profile = self._profile(radiation_profile)
        # u is excess pair density: each generated pair adds one electron and
        # one hole. The net learns its shape, not voltage or Kirchhoff's equations.
        # The training circuit and downstream Xyce both convert this current to voltage.
        if profile is None:
            time = t_s.clamp_min(0)
            duration = exposure_s.clamp_min(0)
            origin = 0.
            network_inputs = (2.0*xi-1.0, t_s/c.time_scale_s, features)
        else:
            # The PCD leading shoulder begins before its 10% display anchor.
            # Shift only the hard carrier gate, never the plotted detector axis.
            origin = profile.origin_s
            time = (t_s-origin).clamp_min(0)
            duration = torch.full_like(time, profile.duration_s)
            safe_exposure = exposure_s.clamp_min(torch.finfo(t_s.dtype).tiny)
            network_inputs = (2.0*xi-1.0, t_s/c.time_scale_s, features,
                              profile.fraction(t_s), profile.cumulative(t_s)/safe_exposure)
        irradiated_time = torch.minimum(time, duration)
        # Prescribed rise/decay factors encode assumptions about buildup and
        # relaxation. expm1 accurately computes exp(z)-1 even when z is near zero.
        # This restricts possible learned waveforms; it is not proof of solving ADE.
        rise = -torch.expm1(-irradiated_time / c.time_scale_s)
        decay = torch.exp(-(time-duration).clamp_min(0)/c.tail_time_s)
        # Softplus makes the NN shape positive. Features were standardized using
        # training shots only by the caller; this module never fits their scale.
        shape = F.softplus(self.net(torch.cat(network_inputs, dim=1)))
        # Hard conditions: zero excess before/at the trigger; 4*xi*(1-xi) sets
        # u=0 at both absorbing boundaries (xi=0,1) for all times. These conditions
        # are built into the field, not separate pre-trigger/boundary loss terms.
        # After exposure the delayed response has an exponential tail; there is
        # no response-dependent cutoff and no exact finite tail endpoint here.
        support = ((t_s > origin) & (dose_rate > 0) & (exposure_s > 0)).to(t_s.dtype)
        return (c.carrier_scale_cm3 * dose_rate.clamp_min(0) / c.dose_reference_rad_s
                * rise * decay * support * 4.0 * xi * (1.0 - xi) * shape)

    def diffusion(self, excess_cm3: Tensor) -> Tensor:
        """D_a(u), cm²/s; minority-hole limit Dp, high-injection harmonic limit."""
        c = self.config
        # Ambipolar diffusion means the electron/hole excess moves together.
        # n=n0+u and p=p0+u are total electron/hole densities; n0*p0=ni^2.
        # For u << n0, D approaches the minority-hole value Dp. For u >> n0,
        # it approaches 2*Dn*Dp/(Dn+Dp), so diffusion changes with carrier density.
        # Ratios in concentration-scale units avoid unnecessarily large products.
        n = c.majority_n_cm3 / c.carrier_scale_cm3 + excess_cm3 / c.carrier_scale_cm3
        p = (c.intrinsic_cm3**2 / c.majority_n_cm3) / c.carrier_scale_cm3 + excess_cm3 / c.carrier_scale_cm3
        dn, dp = c.diffusion_n_cm2_s, c.diffusion_p_cm2_s
        return dn * dp * (n + p) / (dn * n + dp * p)

    def drift_velocity(self, excess_cm3: Tensor) -> Tensor:
        """Excess drift-flux coefficient, cm/s, for fixed through-current.

        E0 is the dark quasi-neutral field: J0/q=(mu_n*n0+mu_p*p0)*E0.
        Subtracting dark hole flux gives F_excess=v(u)*u. It recovers
        positive minority-hole drift for n-type material, E0 > 0.
        """
        c = self.config
        n = c.majority_n_cm3 / c.carrier_scale_cm3 + excess_cm3 / c.carrier_scale_cm3
        p = (c.intrinsic_cm3**2 / c.majority_n_cm3) / c.carrier_scale_cm3 + excess_cm3 / c.carrier_scale_cm3
        # Einstein relation: mobility mu=D/V_T, in cm^2/(V s).
        # This simplified drift model assumes a fixed dark through-current,
        # rather than solving for the internal electric field with Poisson's law.
        mn = c.diffusion_n_cm2_s / c.thermal_voltage_V
        mp = c.diffusion_p_cm2_s / c.thermal_voltage_V
        imbalance = (c.majority_n_cm3 - c.intrinsic_cm3**2 / c.majority_n_cm3) / c.carrier_scale_cm3
        return mn * mp * imbalance / (mn * n + mp * p) * c.electric_field_V_cm

    def recombination(self, excess_cm3: Tensor) -> dict[str, Tensor]:
        """Return excess SRH and Auger pair-loss rates, cm^-3 s^-1.

        n0*p0=ni² and np-ni²=u*(n0+p0+u); the latter expression avoids
        cancellation at small u. Multiplication order avoids squaring large n.
        """
        c = self.config
        # Recombination removes excess pairs. SRH models loss through traps;
        # Auger models loss that transfers energy to another carrier and grows
        # strongly at high injection. Both outputs are rates, not lifetimes.
        u = excess_cm3
        n0 = c.majority_n_cm3
        p0 = c.intrinsic_cm3**2 / n0
        n, p = n0 + u, p0 + u
        # np-ni^2 = u*(n0+p0+u) avoids subtracting almost equal large numbers.
        # SRH: cm^-6 / (s*cm^-3) = cm^-3/s.
        srh = u * ((n0 + p0 + u) / (c.srh_tau_p_s * (n + c.intrinsic_cm3) + c.srh_tau_n_s * (p + c.intrinsic_cm3)))
        # Auger: (cm^6/s * cm^-3) * cm^-6 = cm^-3/s.
        # Loss is exactly zero when u=0, and scales approximately as u^3 at high u.
        auger = ((c.auger_n_cm6_s * n + c.auger_p_cm6_s * p) * (n0 + p0 + u)) * u
        return {"srh": srh, "auger": auger, "total": srh + auger}

    def diffusion_divergence(self, excess_cm3: Tensor, xi: Tensor) -> Tensor:
        """Physical (D(u) u_x)_x, including D'(u) u_x², cm^-3 s^-1."""
        # Differentiate the whole product: D*u_xx + (dD/du)*u_x^2.
        # Autograd differentiates xi=x/L, so two x derivatives require 1/L^2.
        return _grad(self.diffusion(excess_cm3) * _grad(excess_cm3, xi), xi) / self.config.length_cm**2

    def particle_flux(self, excess_cm3: Tensor, xi: Tensor) -> Tensor:
        """Signed +x particle flux -D u_x + v u, cm^-2 s^-1."""
        # Diffusion flows down the density gradient; drift adds v*u.
        # Convert du/dxi to du/dx with 1/L. Positive flux points toward +x.
        return -self.diffusion(excess_cm3) * _grad(excess_cm3, xi) / self.config.length_cm + self.drift_velocity(excess_cm3) * excess_cm3

    def residual_terms(self, xi: Tensor, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor, *,
                       radiation_profile: RadiationProfile | None = None) -> dict[str, Tensor]:
        with torch.enable_grad():
            xi, t_s = map(_column, (xi, t_s))
            # PDE evaluation needs derivatives of u with respect to coordinates.
            # If needed, create coordinate leaves without changing caller tensors.
            xi = xi if xi.requires_grad else xi.detach().clone().requires_grad_(True)
            t_s = t_s if t_s.requires_grad else t_s.detach().clone().requires_grad_(True)
            u = self.fields(xi, t_s, features, dose_rate, exposure_s, radiation_profile=radiation_profile)
            # Differentiate physical seconds directly. Autograd already includes
            # the 1/time_scale_s chain rule inside the network; do not add it twice.
            temporal = _grad(u, t_s)
            diffusion = self.diffusion_divergence(u, xi)
            drift = _grad(self.drift_velocity(u) * u, xi) / self.config.length_cm
            recombination = self.recombination(u)["total"]
            generation = self.generation(t_s, dose_rate, exposure_s, radiation_profile=radiation_profile)
            # Conservation: u_t = diffusion - drift - recombination + generation.
            # Moving everything to the left gives a residual that should be zero.
            # Each term has units cm^-3/s; it is evaluated at sampled PDE points,
            # even where no carrier-density measurement exists.
            physical = temporal - diffusion + drift + recombination - generation
            # Multiply by time_scale/carrier_scale to get a dimensionless error.
            # The training pipeline squares and weights this residual with the
            # measured-current fit; a small data loss alone need not solve the PDE.
            return {"temporal": temporal, "diffusion": diffusion, "drift": drift,
                    "recombination": recombination, "generation": generation,
                    "physical": physical, "normalized": physical * (self.config.time_scale_s / self.config.carrier_scale_cm3)}

    def residual(self, xi: Tensor, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor, *,
                 radiation_profile: RadiationProfile | None = None) -> Tensor:
        return self.residual_terms(xi, t_s, features, dose_rate, exposure_s,
                                   radiation_profile=radiation_profile)["normalized"]

    def current(self, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor, *,
                radiation_profile: RadiationProfile | None = None) -> dict[str, Tensor]:
        # Even prediction needs spatial derivatives to compute boundary flux.
        # Temporarily enable autograd under torch.no_grad(); detach only the final
        # values when no training gradient was requested by the caller.
        keep_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            t_s = _column(t_s)
            left = torch.zeros_like(t_s, requires_grad=True)
            right = torch.ones_like(t_s, requires_grad=True)
            u_left = self.fields(left, t_s, features, dose_rate, exposure_s, radiation_profile=radiation_profile)
            u_right = self.fields(right, t_s, features, dose_rate, exposure_s, radiation_profile=radiation_profile)
            # Each time sample is evaluated at both ends of the slab. The left
            # outward direction is -x, hence total outward flux = F(right)-F(left).
            # u is zero at these boundaries, but its slope need not be zero.
            # This treats both surfaces as collectors; it is an effective slab
            # approximation, not a full junction geometry or weighting-field model.
            outward = self.particle_flux(u_right, right) - self.particle_flux(u_left, left)
            # Delayed: q [C/pair] * A [cm^2] * flux [pairs/(cm^2 s)] = amperes.
            delayed = ELEMENTARY_CHARGE_C * self.area_cm2 * outward
            # Prompt: q*A*W*G collects generation in depletion volume A*W.
            # It vanishes when generation ends; delayed collection may remain.
            prompt = ELEMENTARY_CHARGE_C * self.area_cm2 * self.config.depletion_width_cm * self.generation(
                t_s, dose_rate, exposure_s, radiation_profile=radiation_profile)
            if self.config.learn_prompt_ratio:
                prompt = prompt * self.prompt_ratio
            parts = {"total": prompt + delayed, "prompt": prompt, "delayed": delayed}
        return parts if keep_graph else {key: value.detach() for key, value in parts.items()}

    # model(...) calls forward and returns current in A, shape (N,1).
    # Instrumentation polarity and conversion to an Xyce source belong to callers.
    def forward(self, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor, *,
                radiation_profile: RadiationProfile | None = None) -> Tensor:
        return self.current(t_s, features, dose_rate, exposure_s, radiation_profile=radiation_profile)["total"]

    def current_terms(self, t_s: Tensor, features: Tensor, dose_rate: Tensor, exposure_s: Tensor, *,
                      radiation_profile: RadiationProfile | None = None) -> dict[str, Tensor]:
        """Explicit alias for the existing total/prompt/delayed current breakdown."""
        return self.current(t_s, features, dose_rate, exposure_s, radiation_profile=radiation_profile)

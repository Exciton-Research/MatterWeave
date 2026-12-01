"""Nose-Hoover chains using the LAMMPS fix nh symmetric splitting."""

import json
from dataclasses import dataclass, field
from math import exp, isfinite
from numbers import Real


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class NoseHoover:
    """Fixed-volume control; extra_dof excludes prescribed velocity constraints."""

    temperature: float
    tdamp: float
    tchain: int = 3
    tloop: int = 1
    final_temperature: float | None = None
    ramp_steps: int | None = None
    extra_dof: int = field(default=0, kw_only=True)

    def __post_init__(self):
        if type(self.extra_dof) is not int or self.extra_dof < 0:
            raise ValueError('extra_dof must be a nonnegative integer')
        _positive(self.temperature, "temperature")
        _positive(self.tdamp, "tdamp")
        _integer(self.tchain, "tchain")
        _integer(self.tloop, "tloop")
        if (self.final_temperature is None) != (self.ramp_steps is None):
            raise ValueError("a temperature ramp requires final_temperature and ramp_steps")
        if self.final_temperature is not None:
            _positive(self.final_temperature, "final_temperature")
            _integer(self.ramp_steps, "ramp_steps")

    def target(self, step):
        if type(step) is not int or step < 0:
            raise ValueError("target step must be a nonnegative integer")
        if self.ramp_steps is None:
            return self.temperature
        fraction = min(step / self.ramp_steps, 1.)
        return (1-fraction)*self.temperature + fraction*self.final_temperature


class _Chain:
    def __init__(self, count, temperature, masses, state=None):
        self.rates = [0.] * count
        self.accelerations = [0.] + [-temperature/m for m in masses[1:]]
        self.coordinates = [0.] * count
        if state is not None:
            if (not isinstance(state, dict) or not {"rates", "accelerations"} <= set(state)
                    or set(state) - {"rates", "accelerations", "coordinates"}):
                raise ValueError("invalid thermostat chain state")
            for name in ("rates", "accelerations", "coordinates"):
                values = state.get(name, [0.]*count)
                if (not isinstance(values, list) or len(values) != count or
                        any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in values)):
                    raise ValueError("expected finite thermostat chain rates and accelerations")
                setattr(self, name, list(map(float, values)))

    def advance(self, mvv, target, temperature, masses, dt, loops):
        # Higher-chain accelerations belong to the previous half-step. Retain
        # them across target changes and restarts, just as fix nh does.
        rates = self.rates + [0.]
        acceleration = self.accelerations
        acceleration[0] = (mvv-target)/masses[0]
        scale = 1.
        h = dt/loops
        for _ in range(loops):
            for i in range(len(masses)-1, -1, -1):
                damping = exp(-h/8 * rates[i+1])
                rates[i] = (rates[i]*damping + acceleration[i]*h/4)*damping
            factor = exp(-h/2*rates[0])
            scale *= factor
            mvv *= factor*factor
            acceleration[0] = (mvv-target)/masses[0]
            for i in range(len(masses)):
                self.coordinates[i] += h/2*rates[i]
            for i in range(len(masses)):
                damping = exp(-h/8 * rates[i+1])
                if i:
                    acceleration[i] = (masses[i-1]*rates[i-1]**2-temperature)/masses[i]
                rates[i] = (rates[i]*damping + acceleration[i]*h/4)*damping
        self.rates = rates[:-1]
        if not all(map(isfinite, self.rates + acceleration + self.coordinates)) or not isfinite(scale):
            raise ValueError("thermostat chain exceeds finite range")
        return scale

    def state(self):
        return dict(rates=self.rates[:], accelerations=self.accelerations[:], coordinates=self.coordinates[:])

    def energy(self, temperature, masses, dof):
        # JSON restores Python floats. Explicit conversion gives the same
        # summation before/after restart when integration produced NumPy
        # scalars (Python 3.12+ compensates sums of native floats only).
        return (sum(.5*float(m)*float(r)*float(r) for m,r in zip(masses,self.rates)) +
                float(temperature)*(dof*float(self.coordinates[0])+sum(map(float,self.coordinates[1:]))))


def _masses(count, temperature, damp, dof):
    masses = [temperature*damp**2] * count
    masses[0] *= dof
    if not all(isfinite(m) and m > 0 for m in masses):
        raise ValueError("thermostat parameters give an unrepresentable extended mass")
    return masses


class _NVTIntegrator:
    def __init__(self, settings, count, dt, state=None, start_step=0, dof=None):
        self.settings, self.dof, self.dt = settings, (3*count if dof is None else dof)-settings.extra_dof, dt
        if self.dof <= 0:
            raise ValueError('NVT requires positive unconstrained degrees of freedom')
        self.step = start_step
        masses = self.masses(start_step)
        if state is not None:
            state = json.loads(state)
            if not isinstance(state, dict) or set(state) != {"particle"}:
                raise ValueError("invalid NVT chain state")
        self.chain = _Chain(settings.tchain, settings.target(start_step), masses,
                            state["particle"] if state else None)
        if settings.final_temperature is not None:
            _masses(settings.tchain, settings.final_temperature, settings.tdamp, self.dof)

    def masses(self, step):
        return _masses(self.settings.tchain, self.settings.target(step), self.settings.tdamp, self.dof)

    def energy(self, physical, box):
        if self.settings.final_temperature is not None:
            return None
        return physical + self.chain.energy(self.settings.temperature, self.masses(self.step), self.dof)

    @property
    def chain_state(self):
        return json.dumps(dict(particle=self.chain.state()), allow_nan=False)

    def advance(self, x, v, box, forces, mass, kinetic, virial, step):
        self.step = step
        temperature = self.settings.target(step)
        scale = self.chain.advance(2*kinetic, self.dof*temperature, temperature,
                                   self.masses(step), self.dt, self.settings.tloop)
        v = v*scale + self.dt/2*forces/mass
        return x + self.dt*v, v, box

    def finish(self, v, box, forces, mass, virial, project_velocity=None):
        v = v + self.dt/2*forces/mass
        if project_velocity is not None:
            v = project_velocity(v)
        temperature = self.settings.target(self.step)
        mvv = float((mass*v*v).sum())
        return v*self.chain.advance(mvv, self.dof*temperature, temperature,
                                    self.masses(self.step), self.dt, self.settings.tloop)

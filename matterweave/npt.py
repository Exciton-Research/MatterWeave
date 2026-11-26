"""Isotropic and independent-axis Nose-Hoover NPT in reduced units."""

import json
from dataclasses import dataclass
from math import exp, isfinite, prod
from numbers import Real
from typing import NamedTuple

from .nhchains import _Chain, _integer, _masses


@dataclass(frozen=True)
class IsotropicNPT:
    """NPT targets and damping times, with an optional absolute-step linear ramp."""

    temperature: float
    pressure: float
    tdamp: float
    pdamp: float
    final_temperature: float | None = None
    final_pressure: float | None = None
    ramp_steps: int | None = None
    tchain: int = 1
    pchain: int = 1
    tloop: int = 1
    ploop: int = 1

    def __post_init__(self):
        for name in ("tchain", "pchain", "tloop", "ploop"):
            _integer(getattr(self, name), name)
        for name in ("temperature", "pressure", "tdamp", "pdamp", "final_temperature", "final_pressure"):
            value = getattr(self, name)
            if name.startswith("final_") and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"NPT {name} must be finite")
            if name not in ("pressure", "final_pressure") and value <= 0:
                raise ValueError(f"NPT {name} must be positive")
            object.__setattr__(self, name, float(value))

        has_final = self.final_temperature is not None or self.final_pressure is not None
        if has_final != (self.ramp_steps is not None) or (self.ramp_steps is not None and
                (type(self.ramp_steps) is not int or self.ramp_steps < 1)):
            raise ValueError("an NPT ramp requires a final target and positive integer ramp_steps")

    def targets(self, step):
        """Return temperature and pressure targets at a nonnegative absolute step."""
        if type(step) is not int or step < 0:
            raise ValueError("target step must be a nonnegative integer")
        if self.ramp_steps is None or step == 0:
            return self.temperature, self.pressure
        fraction = min(step / self.ramp_steps, 1.)
        temperature = self.temperature if self.final_temperature is None else (
            (1-fraction)*self.temperature + fraction*self.final_temperature)
        pressure = self.pressure if self.final_pressure is None else (
            (1-fraction)*self.pressure + fraction*self.final_pressure)
        return temperature, pressure


class _Rates(NamedTuple):
    particle_bath: float = 0.
    piston: float = 0.
    piston_bath: float = 0.


class AnisotropicNPT(IsotropicNPT):
    """Independent x/y/z lengths under a common external scalar pressure.

    Matches LAMMPS fix npt aniso with couple none, including the MTK terms.
    Orthorhombic fully periodic cells; no shear or deviatoric target stress.
    Settings and ramp conventions are the same as IsotropicNPT.
    """


def npt_from_spec(spec):
    params = dict(spec)
    mode = params.pop('mode','iso')
    if mode not in ('iso','aniso'):
        raise ValueError('NPT mode must be iso or aniso')
    try:
        return (AnisotropicNPT if mode == 'aniso' else IsotropicNPT)(**params)
    except TypeError as exc:
        raise ValueError(f'invalid NPT settings: {exc}') from exc


class _AnisotropicRates(NamedTuple):
    particle_bath: float = 0.
    piston_x: float = 0.
    piston_y: float = 0.
    piston_z: float = 0.
    piston_bath: float = 0.


class _IsotropicIntegrator:
    """Thermostats for particle velocities and the isotropic piston."""

    def __init__(self, settings, count, dt, rates, start_step=0, chain_state=None):
        self.settings = settings
        self.count = count
        self.dt = dt
        self.target_mvv = 3*count*settings.temperature
        self.particle_mass = self.target_mvv * settings.tdamp**2
        self.piston_mass = (count+1)*settings.temperature * settings.pdamp**2
        self.bath_mass = settings.temperature * settings.pdamp**2
        if not all(isfinite(m) and m > 0 for m in (self.particle_mass, self.piston_mass, self.bath_mass)):
            raise ValueError("NPT damping parameters give an unrepresentable extended mass")
        if settings.final_temperature is not None:
            final_mass = 3*count*settings.final_temperature * settings.tdamp**2
            if not isfinite(final_mass) or final_mass <= 0:
                raise ValueError("NPT final temperature gives an unrepresentable extended mass")
        self._set_targets(start_step)
        if rates is None:
            self.rates = _Rates()
        else:
            if len(rates) != 3 or any(isinstance(x, bool) or not isinstance(x, Real)
                                      or not isfinite(x) for x in rates):
                raise ValueError("expected three finite NPT rates")
            self.rates = _Rates(*map(float, rates))
        self.chained = any(getattr(settings, name) != 1 for name in ("tchain", "pchain", "tloop", "ploop"))
        self.particle_coordinate = self.piston_coordinate = 0.
        if chain_state is not None and not self.chained:
            saved = json.loads(chain_state)
            if (not isinstance(saved, dict) or set(saved) != {"particle_coordinate", "piston_coordinate"}
                    or any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in saved.values())):
                raise ValueError("invalid NPT thermostat coordinates")
            self.particle_coordinate, self.piston_coordinate = saved["particle_coordinate"], saved["piston_coordinate"]
        if self.chained:
            state = json.loads(chain_state) if chain_state is not None else None
            if state is not None and (not isinstance(state, dict) or set(state) != {"particle", "piston"}):
                raise ValueError("invalid NPT chain state")
            self.particle_chain = _Chain(settings.tchain, self.temperature,
                                         _masses(settings.tchain, self.temperature, settings.tdamp, 3*count),
                                         state["particle"] if state else None)
            self.piston_chain = _Chain(settings.pchain, self.temperature,
                                       _masses(settings.pchain, settings.temperature, settings.pdamp, 1),
                                       state["piston"] if state else None)
            if state is None:
                self.particle_chain.rates[0] = self.rates.particle_bath
                self.piston_chain.rates[0] = self.rates.piston_bath

    @property
    def chain_state(self):
        if not self.chained:
            return json.dumps(dict(particle_coordinate=self.particle_coordinate,
                                   piston_coordinate=self.piston_coordinate), allow_nan=False)
        return json.dumps(dict(particle=self.particle_chain.state(), piston=self.piston_chain.state()),
                          allow_nan=False)

    def _particle_bath(self, rate, mvv):
        if not self.chained:
            rate, scale, increment = self._thermostat(rate, mvv, self.target_mvv, self.particle_mass)
            self.particle_coordinate += increment
            return rate, scale
        scale = self.particle_chain.advance(mvv, self.target_mvv, self.temperature,
                    _masses(self.settings.tchain, self.temperature, self.settings.tdamp, 3*self.count),
                    self.dt, self.settings.tloop)
        return self.particle_chain.rates[0], scale

    def _set_targets(self, step):
        self.temperature, self.pressure = self.settings.targets(step)
        self.target_mvv = 3*self.count*self.temperature
        # LAMMPS updates the particle thermostat mass with its target, while
        # the piston and piston-thermostat masses retain their reference values.
        self.particle_mass = self.target_mvv * self.settings.tdamp**2

    def _thermostat(self, rate, mvv, target, mass):
        rate += self.dt/4 * ((mvv-target)/mass)
        increment = self.dt/2*rate
        scale = exp(-self.dt/2 * rate)
        rate += self.dt/4 * ((mvv*scale*scale-target)/mass)
        return rate, scale, increment

    def _piston_bath(self, rate, piston):
        mvv = 3*self.piston_mass*piston*piston
        if self.chained:
            scale = self.piston_chain.advance(mvv, self.temperature, self.temperature,
                        _masses(self.settings.pchain, self.settings.temperature, self.settings.pdamp, 1),
                        self.dt, self.settings.ploop)
            rate = self.piston_chain.rates[0]
        else:
            rate, scale, increment = self._thermostat(rate, mvv, self.temperature, self.bath_mass)
            self.piston_coordinate += increment
        return rate, piston*scale

    def energy(self, physical, box):
        if self.settings.final_temperature is not None or self.settings.final_pressure is not None:
            return None
        temperature = self.temperature
        if self.chained:
            bath = self.particle_chain.energy(temperature,
                _masses(self.settings.tchain, temperature, self.settings.tdamp, 3*self.count), 3*self.count)
            bath += self.piston_chain.energy(temperature,
                _masses(self.settings.pchain, temperature, self.settings.pdamp, 1), 1)
        else:
            bath = (.5*self.particle_mass*self.rates.particle_bath**2 +
                    3*self.count*temperature*self.particle_coordinate +
                    .5*self.bath_mass*self.rates.piston_bath**2 + temperature*self.piston_coordinate)
        return physical + self.pressure*prod(map(float, box)) + 1.5*self.piston_mass*self.rates.piston**2 + bath

    def _piston_kick(self, piston, mvv, virial, box):
        # V(P-Ptarget), plus the isotropic MTK kinetic correction.
        drive = (mvv + sum(virial[:3]) + mvv/self.count)/3 - self.pressure*prod(map(float, box))
        return piston + self.dt/2 * drive/self.piston_mass

    def _velocity_scale(self, piston):
        return exp(-self.dt/2 * piston * (1 + 1/self.count))

    def advance(self, x, v, box, forces, mass, kinetic, virial, step):
        bath, piston, piston_bath = self.rates
        piston_bath, piston = self._piston_bath(piston_bath, piston)
        # The first piston thermostat half-step uses the previous target.
        self._set_targets(step)
        bath, scale = self._particle_bath(bath, 2*kinetic)
        piston = self._piston_kick(piston, 2*kinetic*scale*scale, virial, box)
        v = v * (scale*self._velocity_scale(piston)) + self.dt/2 * forces/mass
        dilation = exp(self.dt/2 * piston)
        x = (x*dilation + self.dt*v)*dilation
        box = box*dilation*dilation
        self.rates = _Rates(bath, piston, piston_bath)
        return x, v, box

    def finish(self, v, box, forces, mass, virial):
        bath, piston, piston_bath = self.rates
        v = (v + self.dt/2 * forces/mass)*self._velocity_scale(piston)
        mvv = float((mass*v*v).sum())
        piston = self._piston_kick(piston, mvv, virial, box)
        bath, scale = self._particle_bath(bath, mvv)
        piston_bath, piston = self._piston_bath(piston_bath, piston)
        self.rates = _Rates(bath, piston, piston_bath)
        if not all(map(isfinite, self.rates)):
            raise ValueError("NPT rates exceed finite range")
        return v*scale


class _AnisotropicIntegrator(_IsotropicIntegrator):
    """Three independent piston rates, coupled through the MTK trace term."""

    def __init__(self, settings, count, dt, rates, start_step=0, chain_state=None):
        super().__init__(settings,count,dt,None,start_step,chain_state)
        if rates is None:
            self.rates = _AnisotropicRates()
        else:
            if len(rates) != 5 or any(isinstance(x,bool) or not isinstance(x,Real) or not isfinite(x) for x in rates):
                raise ValueError('expected five finite anisotropic NPT rates')
            self.rates = _AnisotropicRates(*map(float,rates))
        if self.chained and chain_state is None:
            self.particle_chain.rates[0] = self.rates.particle_bath
            self.piston_chain.rates[0] = self.rates.piston_bath

    def _piston_bath(self, rate, piston):
        mvv = self.piston_mass*sum(p*p for p in piston)
        if self.chained:
            scale = self.piston_chain.advance(mvv,3*self.temperature,self.temperature,
                        _masses(self.settings.pchain,self.settings.temperature,self.settings.pdamp,1),
                        self.dt,self.settings.ploop)
            rate = self.piston_chain.rates[0]
        else:
            rate,scale,increment = self._thermostat(rate,mvv,3*self.temperature,self.bath_mass)
            self.piston_coordinate += increment
        return rate,tuple(p*scale for p in piston)

    def _piston_kick(self, piston, diagonal, virial, box):
        correction = sum(diagonal)/(3*self.count)
        target = self.pressure*prod(map(float,box))
        return tuple(p+self.dt/2*(k+w+correction-target)/self.piston_mass
                     for p,k,w in zip(piston,diagonal,virial[:3]))

    def _velocity_scale(self, piston):
        correction = sum(piston)/(3*self.count)
        return tuple(exp(-self.dt/2*(p+correction)) for p in piston)

    def advance(self, x, v, box, forces, mass, kinetic, virial, step):
        bath,px,py,pz,piston_bath = self.rates
        piston_bath,piston = self._piston_bath(piston_bath,(px,py,pz))
        self._set_targets(step)
        bath,scale = self._particle_bath(bath,2*kinetic)
        diagonal = tuple(float(k)*scale*scale for k in (mass*v*v).sum(axis=0))
        piston = self._piston_kick(piston,diagonal,virial,box)
        v = (v*scale)*self._velocity_scale(piston)+self.dt/2*forces/mass
        dilation = tuple(exp(self.dt/2*p) for p in piston)
        x = (x*dilation+self.dt*v)*dilation
        box = (box*dilation)*dilation
        self.rates = _AnisotropicRates(bath,*piston,piston_bath)
        return x,v,box

    def finish(self, v, box, forces, mass, virial):
        bath,px,py,pz,piston_bath = self.rates
        piston = (px,py,pz)
        v = (v+self.dt/2*forces/mass)*self._velocity_scale(piston)
        diagonal = tuple(map(float,(mass*v*v).sum(axis=0)))
        piston = self._piston_kick(piston,diagonal,virial,box)
        bath,scale = self._particle_bath(bath,sum(diagonal))
        piston_bath,piston = self._piston_bath(piston_bath,piston)
        self.rates = _AnisotropicRates(bath,*piston,piston_bath)
        if not all(map(isfinite,self.rates)):
            raise ValueError('anisotropic NPT rates exceed the finite range')
        return v*scale

    def energy(self, physical, box):
        if self.settings.final_temperature is not None or self.settings.final_pressure is not None:
            return None
        temperature = self.temperature
        if self.chained:
            bath = self.particle_chain.energy(temperature,
                _masses(self.settings.tchain,temperature,self.settings.tdamp,3*self.count),3*self.count)
            bath += self.piston_chain.energy(temperature,
                _masses(self.settings.pchain,temperature,self.settings.pdamp,1),3)
        else:
            bath = (.5*self.particle_mass*self.rates.particle_bath**2+
                    3*self.count*temperature*self.particle_coordinate+
                    .5*self.bath_mass*self.rates.piston_bath**2+3*temperature*self.piston_coordinate)
        kinetic = .5*self.piston_mass*sum(p*p for p in self.rates[1:4])
        return physical+self.pressure*prod(map(float,box))+kinetic+bath

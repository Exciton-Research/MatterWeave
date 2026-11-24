"""Isotropic Nose-Hoover NPT integration in reduced units."""

from dataclasses import dataclass
from math import exp, isfinite, prod
from numbers import Real
from typing import NamedTuple


@dataclass(frozen=True)
class IsotropicNPT:
    """Constant targets and thermostat/barostat damping times in reduced units."""

    temperature: float
    pressure: float
    tdamp: float
    pdamp: float

    def __post_init__(self):
        for name in ("temperature", "pressure", "tdamp", "pdamp"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"NPT {name} must be finite")
            if name != "pressure" and value <= 0:
                raise ValueError(f"NPT {name} must be positive")
            object.__setattr__(self, name, float(value))


class _Rates(NamedTuple):
    particle_bath: float = 0.
    piston: float = 0.
    piston_bath: float = 0.


class _IsotropicIntegrator:
    """One thermostat each for the particle velocities and the isotropic piston."""

    def __init__(self, settings, count, dt, rates):
        self.settings = settings
        self.count = count
        self.dt = dt
        self.target_mvv = 3*count*settings.temperature
        self.particle_mass = self.target_mvv * settings.tdamp**2
        self.piston_mass = (count+1)*settings.temperature * settings.pdamp**2
        self.bath_mass = settings.temperature * settings.pdamp**2
        if not all(isfinite(m) and m > 0 for m in (self.particle_mass, self.piston_mass, self.bath_mass)):
            raise ValueError("NPT damping parameters give an unrepresentable extended mass")
        if rates is None:
            self.rates = _Rates()
        else:
            if len(rates) != 3 or any(isinstance(x, bool) or not isinstance(x, Real)
                                      or not isfinite(x) for x in rates):
                raise ValueError("expected three finite NPT rates")
            self.rates = _Rates(*map(float, rates))

    def _thermostat(self, rate, mvv, target, mass):
        rate += self.dt/4 * ((mvv-target)/mass)
        scale = exp(-self.dt/2 * rate)
        rate += self.dt/4 * ((mvv*scale*scale-target)/mass)
        return rate, scale

    def _piston_bath(self, rate, piston):
        mvv = 3*self.piston_mass*piston*piston
        rate, scale = self._thermostat(rate, mvv, self.settings.temperature, self.bath_mass)
        return rate, piston*scale

    def _piston_kick(self, piston, mvv, virial, box):
        # V(P-Ptarget), plus the isotropic MTK kinetic correction.
        drive = (mvv + sum(virial[:3]) + mvv/self.count)/3 - self.settings.pressure*prod(map(float, box))
        return piston + self.dt/2 * drive/self.piston_mass

    def _velocity_scale(self, piston):
        return exp(-self.dt/2 * piston * (1 + 1/self.count))

    def advance(self, x, v, box, forces, mass, kinetic, virial):
        bath, piston, piston_bath = self.rates
        piston_bath, piston = self._piston_bath(piston_bath, piston)
        bath, scale = self._thermostat(bath, 2*kinetic, self.target_mvv, self.particle_mass)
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
        bath, scale = self._thermostat(bath, mvv, self.target_mvv, self.particle_mass)
        piston_bath, piston = self._piston_bath(piston_bath, piston)
        self.rates = _Rates(bath, piston, piston_bath)
        if not all(map(isfinite, self.rates)):
            raise ValueError("NPT rates exceed finite range")
        return v*scale

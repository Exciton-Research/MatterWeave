"""Isotropic, independent-axis and triclinic Nose-Hoover NPT in reduced units."""

import json
from dataclasses import dataclass, field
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
    mtk: bool = True
    dilate_particles: tuple = None
    extra_dof: int = field(default=0, kw_only=True)

    def __post_init__(self):
        if type(self.extra_dof) is not int or self.extra_dof < 0:
            raise ValueError('extra_dof must be a nonnegative integer')
        if self.dilate_particles is not None:
            try:
                selected = tuple(self.dilate_particles)
            except TypeError as exc:
                raise ValueError('dilate_particles must contain distinct integer particle rows') from exc
            if any(type(i) is not int or i < 0 for i in selected) or len(set(selected)) != len(selected):
                raise ValueError('dilate_particles must contain distinct nonnegative integer particle rows')
            object.__setattr__(self,'dilate_particles',tuple(sorted(selected)))
        if type(self.mtk) is not bool:
            raise ValueError('NPT mtk must be true or false')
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

        has_final = (self.final_temperature is not None or self.final_pressure is not None
                     or getattr(self,'_axis_ramp',False))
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


@dataclass(frozen=True)
class AxisNPT(AnisotropicNPT):
    """Selected orthorhombic lengths under a shared scalar pressure target.

    Coupled axes retain their length ratios. MTK uses all translational
    kinetic work, with the same 3*N denominator as the full-axis modes.
    """

    axes: tuple = ('x','y','z')
    couple: str = 'none'
    axis_controls: tuple = ()

    def __post_init__(self):
        try:
            controls = tuple(tuple(row) for row in self.axis_controls)
        except TypeError as exc:
            raise ValueError('axis_controls require axis, initial pressure, final pressure and damping rows') from exc
        seen,normalized = set(),[]
        for row in controls:
            if len(row) != 4 or row[0] not in ('x','y','z') or row[0] in seen:
                raise ValueError('axis_controls require one distinct x/y/z pressure and damping row per axis')
            if any(isinstance(v,bool) or not isinstance(v,Real) or not isfinite(v) for v in row[1:]) or row[3] <= 0:
                raise ValueError('axis pressure targets must be finite and damping positive')
            seen.add(row[0])
            normalized.append((row[0],*map(float,row[1:])))
        object.__setattr__(self,'axis_controls',tuple(sorted(normalized)))
        object.__setattr__(self,'_axis_ramp',any(row[1] != row[2] for row in normalized))
        super().__post_init__()
        try:
            axes = tuple(self.axes)
        except TypeError as exc:
            raise ValueError('NPT axes must select x, y or z') from exc
        if not axes or any(a not in ('x','y','z') for a in axes) or len(set(axes)) != len(axes):
            raise ValueError('NPT axes must be distinct selections from x, y and z')
        axes = tuple(a for a in 'xyz' if a in axes)
        if self.couple not in ('none','xy','xz','yz','xyz'):
            raise ValueError('NPT couple must be none, xy, xz, yz or xyz')
        coupled = () if self.couple == 'none' else tuple('xyz'.index(a) for a in self.couple)
        if any('xyz'[i] not in axes for i in coupled):
            raise ValueError('coupled NPT axes must all be selected')
        selected = tuple('xyz'.index(a) for a in axes)
        groups = ([coupled] if coupled else [])+[(i,) for i in selected if i not in coupled]
        object.__setattr__(self,'axes',axes)
        object.__setattr__(self,'_groups',tuple(sorted(groups,key=lambda g:g[0])))
        if any(a not in axes for a,*_ in normalized):
            raise ValueError('axis_controls may only specify selected pressure axes')
        final = self.pressure if self.final_pressure is None else self.final_pressure
        resolved = [(self.pressure,final,self.pdamp) for _ in range(3)]
        for a,start,stop,damp in normalized:
            resolved['xyz'.index(a)] = start,stop,damp
        if any(any(resolved[i] != resolved[group[0]] for i in group) for group in self._groups):
            raise ValueError('coupled pressure axes require identical targets and damping')
        object.__setattr__(self,'_axis_values',tuple(resolved))

    def pressure_targets(self,step):
        # Validate the step through the existing common ramp implementation.
        common = self.targets(step)[1]
        if not self.axis_controls:
            return (common,)*3
        fraction = 0. if self.ramp_steps is None else min(step/self.ramp_steps,1.)
        return tuple(start if fraction == 0. else (1-fraction)*start+fraction*stop
                     for start,stop,_ in self._axis_values)

    def validate_cell(self,cell):
        if any(cell.tilts):
            raise ValueError('selected-axis NPT requires an orthorhombic cell')
        if any(not cell.periodic['xyz'.index(a)] for a in self.axes):
            raise ValueError('each controlled NPT axis must be periodic')


@dataclass(frozen=True)
class TriclinicNPT(AnisotropicNPT):
    """Independent lengths and tilts under scalar normal pressure and zero shear.

    LAMMPS fix npt tri equations, with symmetric shear integration, a fixed
    cell origin and no box flips.
    All six cell components share pdamp; temperature uses all 3*N velocities.
    """

    shear_axes: tuple = ('xy','xz','yz')

    def __post_init__(self):
        super().__post_init__()
        try:
            axes = tuple(self.shear_axes)
        except TypeError as exc:
            raise ValueError('shear_axes must select xy, xz or yz') from exc
        if any(a not in ('xy','xz','yz') for a in axes) or len(set(axes)) != len(axes):
            raise ValueError('shear_axes must be distinct xy/xz/yz components')
        axes = tuple(a for a in ('xy','xz','yz') if a in axes)
        object.__setattr__(self,'shear_axes',axes)
        object.__setattr__(self,'_active_components',(0,1,2)+tuple(3+('xy','xz','yz').index(a) for a in axes))


@dataclass(frozen=True)
class StressNPT(TriclinicNPT):
    """Hydrostatic pressure plus constant deviatoric stress in a reference cell.

    deviatoric order is xx,yy,zz,xy,xz,yz, positive in compression; its
    diagonal trace must be zero. The reference cell is the stage's initial cell.
    """
    deviatoric: tuple = (0.,0.,0.,0.,0.,0.)
    reference_reset_steps: int = 0

    def __post_init__(self):
        super().__post_init__()
        if type(self.reference_reset_steps) is not int or self.reference_reset_steps < 0:
            raise ValueError('reference_reset_steps must be a nonnegative integer')
        try:
            values = tuple(self.deviatoric)
        except TypeError as exc:
            raise ValueError('deviatoric stress requires six finite components') from exc
        if len(values) != 6 or any(isinstance(v,bool) or not isinstance(v,Real) or not isfinite(v) for v in values):
            raise ValueError('deviatoric stress requires six finite components')
        if abs(sum(values[:3])) > 1e-12*max(1.,*(abs(v) for v in values[:3])):
            raise ValueError('deviatoric diagonal stresses must sum to zero')
        object.__setattr__(self,'deviatoric',tuple(map(float,values)))


def npt_from_spec(spec):
    params = dict(spec)
    mode = params.pop('mode','iso')
    modes = dict(iso=IsotropicNPT,aniso=AnisotropicNPT,tri=TriclinicNPT,stress=StressNPT,axes=AxisNPT)
    if not isinstance(mode,str) or mode not in modes:
        raise ValueError('NPT mode must be iso, aniso, tri, stress or axes')
    try:
        return modes[mode](**params)
    except TypeError as exc:
        raise ValueError(f'invalid NPT settings: {exc}') from exc


class _AnisotropicRates(NamedTuple):
    particle_bath: float = 0.
    piston_x: float = 0.
    piston_y: float = 0.
    piston_z: float = 0.
    piston_bath: float = 0.


class _TriclinicRates(NamedTuple):
    particle_bath: float = 0.
    piston_x: float = 0.
    piston_y: float = 0.
    piston_z: float = 0.
    piston_xy: float = 0.
    piston_xz: float = 0.
    piston_yz: float = 0.
    piston_bath: float = 0.


class _IsotropicIntegrator:
    """Thermostats for particle velocities and the isotropic piston."""

    def __init__(self, settings, count, dt, rates, start_step=0, chain_state=None, *, dof=None):
        self.settings = settings
        self.count = count
        selected = settings.dilate_particles
        if selected is not None and any(i >= count for i in selected):
            raise ValueError('unknown dilate_particles particle row')
        self.partial_dilation = selected is not None and len(selected) != count
        self.dof = (3*count if dof is None else dof)-settings.extra_dof
        if type(self.dof) is not int or self.dof < 1:
            raise ValueError('NPT particle degrees of freedom must be a positive integer')
        self.dt = dt
        self.target_mvv = self.dof*settings.temperature
        self.particle_mass = self.target_mvv * settings.tdamp**2
        self.piston_mass = (count+1)*settings.temperature * settings.pdamp**2
        self.bath_mass = settings.temperature * settings.pdamp**2
        if not all(isfinite(m) and m > 0 for m in (self.particle_mass, self.piston_mass, self.bath_mass)):
            raise ValueError("NPT damping parameters give an unrepresentable extended mass")
        if settings.final_temperature is not None:
            final_mass = self.dof*settings.final_temperature * settings.tdamp**2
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
                                         _masses(settings.tchain, self.temperature, settings.tdamp, self.dof),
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
                    _masses(self.settings.tchain, self.temperature, self.settings.tdamp, self.dof),
                    self.dt, self.settings.tloop)
        return self.particle_chain.rates[0], scale

    def _dilate(self,x,scale):
        if not self.partial_dilation:
            return x*scale
        result = x.copy()
        selected = list(self.settings.dilate_particles)
        result[selected] = x[selected]*scale
        return result

    def _set_targets(self, step):
        self.temperature, self.pressure = self.settings.targets(step)
        self.target_mvv = self.dof*self.temperature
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
        if self.partial_dilation or self.settings.final_temperature is not None or self.settings.final_pressure is not None:
            return None
        temperature = self.temperature
        if self.chained:
            bath = self.particle_chain.energy(temperature,
                _masses(self.settings.tchain, temperature, self.settings.tdamp, self.dof), self.dof)
            bath += self.piston_chain.energy(temperature,
                _masses(self.settings.pchain, temperature, self.settings.pdamp, 1), 1)
        else:
            bath = (.5*self.particle_mass*float(self.rates.particle_bath)**2 +
                    self.dof*temperature*float(self.particle_coordinate) +
                    .5*self.bath_mass*float(self.rates.piston_bath)**2 + temperature*float(self.piston_coordinate))
        return physical + self.pressure*prod(map(float, box)) + 1.5*self.piston_mass*float(self.rates.piston)**2 + bath

    def _piston_kick(self, piston, mvv, virial, box):
        # V(P-Ptarget), plus the isotropic MTK kinetic correction.
        correction = mvv/self.count if self.settings.mtk else 0.
        drive = (mvv + sum(virial[:3]) + correction)/3 - self.pressure*prod(map(float, box))
        return piston + self.dt/2 * drive/self.piston_mass

    def _velocity_scale(self, piston):
        return exp(-self.dt/2 * piston * (1 + (1/self.count if self.settings.mtk else 0.)))

    def advance(self, x, v, box, forces, mass, kinetic, virial, step):
        bath, piston, piston_bath = self.rates
        piston_bath, piston = self._piston_bath(piston_bath, piston)
        # The first piston thermostat half-step uses the previous target.
        self._set_targets(step)
        bath, scale = self._particle_bath(bath, 2*kinetic)
        piston = self._piston_kick(piston, 2*kinetic*scale*scale, virial, box)
        v = v * (scale*self._velocity_scale(piston)) + self.dt/2 * forces/mass
        dilation = exp(self.dt/2 * piston)
        x = self._dilate(self._dilate(x,dilation)+self.dt*v,dilation)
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

    def __init__(self, settings, count, dt, rates, start_step=0, chain_state=None, *, dof=None):
        super().__init__(settings,count,dt,None,start_step,chain_state,dof=dof)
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
        correction = sum(diagonal)/(3*self.count) if self.settings.mtk else 0.
        target = self.pressure*prod(map(float,box))
        return tuple(p+self.dt/2*(k+w+correction-target)/self.piston_mass
                     for p,k,w in zip(piston,diagonal,virial[:3]))

    def _velocity_scale(self, piston):
        correction = sum(piston)/(3*self.count) if self.settings.mtk else 0.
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
        x = self._dilate(self._dilate(x,dilation)+self.dt*v,dilation)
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
        if self.partial_dilation or self.settings.final_temperature is not None or self.settings.final_pressure is not None:
            return None
        temperature = self.temperature
        if self.chained:
            bath = self.particle_chain.energy(temperature,
                _masses(self.settings.tchain,temperature,self.settings.tdamp,self.dof),self.dof)
            bath += self.piston_chain.energy(temperature,
                _masses(self.settings.pchain,temperature,self.settings.pdamp,1),3)
        else:
            bath = (.5*self.particle_mass*float(self.rates.particle_bath)**2+
                    self.dof*temperature*float(self.particle_coordinate)+
                    .5*self.bath_mass*float(self.rates.piston_bath)**2+3*temperature*float(self.piston_coordinate))
        kinetic = .5*self.piston_mass*sum(float(p)*float(p) for p in self.rates[1:4])
        return physical+self.pressure*prod(map(float,box))+kinetic+bath


class _AxisIntegrator(_AnisotropicIntegrator):
    """Selected/coupled diagonal pistons, with conservative MTK work."""

    def __init__(self,settings,count,dt,rates,start_step=0,chain_state=None,*,dof=None):
        self.reference_box = None
        if settings.axis_controls and chain_state is not None:
            saved = json.loads(chain_state)
            if not isinstance(saved,dict) or 'axis_reference_box' not in saved:
                raise ValueError('axis pressure restart requires its reference box')
            reference = saved.pop('axis_reference_box')
            if (not isinstance(reference,list) or len(reference) != 3 or
                    any(isinstance(v,bool) or not isinstance(v,Real) or not isfinite(v) or v <= 0 for v in reference)):
                raise ValueError('axis pressure reference box requires three positive finite lengths')
            self.reference_box = tuple(map(float,reference))
            chain_state = json.dumps(saved,allow_nan=False)
        super().__init__(settings,count,dt,rates,start_step,chain_state,dof=dof)
        self.groups = settings._groups
        self.active = tuple(i for group in self.groups for i in group)
        self.piston_dof = 1 if settings.couple == 'xyz' else len(self.active)
        self.axis_masses = tuple((count+1)*settings.temperature*row[2]**2 for row in settings._axis_values)
        if not all(isfinite(self.axis_masses[i]) and self.axis_masses[i] > 0 for i in self.active):
            raise ValueError('axis damping gives an unrepresentable piston mass')
        self.axis_pdamp = min(settings._axis_values[i][2] for i in self.active) if settings.axis_controls else settings.pdamp
        if settings.axis_controls:
            self.bath_mass = settings.temperature*self.axis_pdamp**2
            if not isfinite(self.bath_mass) or self.bath_mass <= 0:
                raise ValueError('axis damping gives an unrepresentable piston thermostat mass')
            if self.chained and chain_state is None:
                self.piston_chain = _Chain(settings.pchain,self.temperature,
                    _masses(settings.pchain,settings.temperature,self.axis_pdamp,1))
        piston = self.rates[1:4]
        if any(piston[i] != 0. for i in range(3) if i not in self.active):
            raise ValueError('inactive NPT axes must have zero piston rates')
        if any(any(piston[i] != piston[group[0]] for i in group) for group in self.groups):
            raise ValueError('coupled NPT axes must have identical piston rates')

    def _set_targets(self,step):
        super()._set_targets(step)
        self.axis_pressures = self.settings.pressure_targets(step)
        if self.settings.axis_controls:
            active = tuple(i for group in self.settings._groups for i in group)
            self.pressure = sum(self.axis_pressures[i] for i in active)/len(active)

    @property
    def chain_state(self):
        value = super().chain_state
        if not self.settings.axis_controls:
            return value
        saved = json.loads(value)
        saved['axis_reference_box'] = self.reference_box
        return json.dumps(saved,allow_nan=False)

    def _axis_loading(self,box):
        if self.reference_box is None:
            self.reference_box = tuple(map(float,box))
        volume0 = prod(self.reference_box)
        return tuple(volume0*(self.axis_pressures[i]-self.pressure)*
                     (float(box[i])/self.reference_box[i])**2 if i in self.active else 0. for i in range(3))

    def _piston_bath(self,rate,piston):
        mvv = (sum(m*p*p for m,p in zip(self.axis_masses,piston)) if self.settings.axis_controls else
               self.piston_mass*sum(p*p for p in piston))
        target = self.piston_dof*self.temperature
        if self.chained:
            scale = self.piston_chain.advance(mvv,target,self.temperature,
                _masses(self.settings.pchain,self.settings.temperature,self.axis_pdamp,1),self.dt,self.settings.ploop)
            rate = self.piston_chain.rates[0]
        else:
            rate,scale,increment = self._thermostat(rate,mvv,target,self.bath_mass)
            self.piston_coordinate += increment
        return rate,tuple(p*scale for p in piston)

    def _piston_kick(self,piston,diagonal,virial,box):
        correction = sum(diagonal)/(3*self.count) if self.settings.mtk else 0.
        target = self.pressure*prod(map(float,box))
        extra = self._axis_loading(box) if self.settings.axis_controls else (0.,0.,0.)
        result = [0.,0.,0.]
        for group in self.groups:
            driving = sum(diagonal[i]+virial[i]-extra[i] for i in group)/len(group)
            mass = self.axis_masses[group[0]] if self.settings.axis_controls else self.piston_mass
            rate = piston[group[0]]+self.dt/2*(driving+correction-target)/mass
            for i in group:
                result[i] = rate
        return tuple(result)

    def energy(self,physical,box):
        if self.settings.axis_controls:
            self._axis_loading(box)
        if (self.partial_dilation or self.settings.final_temperature is not None or self.settings.final_pressure is not None
                or self.settings._axis_ramp):
            return None
        temperature = self.temperature
        if self.chained:
            bath = self.particle_chain.energy(temperature,
                _masses(self.settings.tchain,temperature,self.settings.tdamp,self.dof),self.dof)
            bath += self.piston_chain.energy(temperature,
                _masses(self.settings.pchain,temperature,self.axis_pdamp,1),self.piston_dof)
        else:
            bath = (.5*self.particle_mass*float(self.rates.particle_bath)**2+
                    self.dof*temperature*float(self.particle_coordinate)+
                    .5*self.bath_mass*float(self.rates.piston_bath)**2+
                    self.piston_dof*temperature*float(self.piston_coordinate))
        if self.settings.axis_controls:
            kinetic = .5*sum(m*float(p)*float(p) for m,p in zip(self.axis_masses,self.rates[1:4]))
            strain = .5*sum(self._axis_loading(box))
        else:
            kinetic = .5*self.piston_mass*sum(float(p)*float(p) for p in self.rates[1:4])
            strain = 0.
        return physical+self.pressure*prod(map(float,box))+kinetic+bath+strain


class _TriclinicIntegrator(_IsotropicIntegrator):
    """Six cell rates in xx,yy,zz,xy,xz,yz order (the native virial order)."""

    def __init__(self, settings, count, dt, rates, start_step=0, chain_state=None, *, cell, dof=None):
        super().__init__(settings,count,dt,None,start_step,chain_state,dof=dof)
        self.cell = cell
        self.active_components = settings._active_components
        self.piston_dof = len(self.active_components)
        if rates is None:
            self.rates = _TriclinicRates()
        else:
            if len(rates) != 8 or any(isinstance(x,bool) or not isinstance(x,Real) or not isfinite(x) for x in rates):
                raise ValueError('expected eight finite triclinic NPT rates')
            self.rates = _TriclinicRates(*map(float,rates))
        if any(self.rates[i+1] != 0. for i in range(6) if i not in self.active_components):
            raise ValueError('inactive shear pistons must have zero rates')
        if self.chained and chain_state is None:
            self.particle_chain.rates[0] = self.rates.particle_bath
            self.piston_chain.rates[0] = self.rates.piston_bath

    def _piston_bath(self, rate, piston):
        mvv = self.piston_mass*sum(p*p for p in piston)
        if self.chained:
            scale = self.piston_chain.advance(mvv,self.piston_dof*self.temperature,self.temperature,
                        _masses(self.settings.pchain,self.settings.temperature,self.settings.pdamp,1),
                        self.dt,self.settings.ploop)
            rate = self.piston_chain.rates[0]
        else:
            rate,scale,increment = self._thermostat(rate,mvv,self.piston_dof*self.temperature,self.bath_mass)
            self.piston_coordinate += increment
        return rate,tuple(p*scale for p in piston)

    def _kinetic_tensor(self, v, mass):
        from .array_md import _outer_sum
        return _outer_sum(v,mass*v)

    def _piston_kick(self, piston, moments, virial, box):
        correction = sum(moments[:3])/(3*self.count) if self.settings.mtk else 0.
        target = self.pressure*prod(map(float,box))
        return tuple(p+self.dt/2*(k+w+(correction-target if a < 3 else 0.))/self.piston_mass
                     if a in self.active_components else 0.
                     for a,(p,k,w) in enumerate(zip(piston,moments,virial)))

    def _pressure_velocity(self, v, piston):
        px,py,pz,pxy,pxz,pyz = piston
        correction = (px+py+pz)/(3*self.count) if self.settings.mtk else 0.
        factors = tuple(exp(-self.dt/4*(p+correction)) for p in (px,py,pz))
        v = v*factors
        # Symmetric xy/yz shear splitting includes their cross term. Omitting
        # it (as in LAMMPS nh_v_press) loses exact time reversibility.
        v[:,0] -= self.dt/4*v[:,1]*pxy+self.dt/2*v[:,2]*pxz
        v[:,1] -= self.dt/2*v[:,2]*pyz
        v[:,0] -= self.dt/4*v[:,1]*pxy
        return v*factors

    def _remap(self, x, piston):
        from .core import Cell
        px,py,pz,pxy,pxz,pyz = piston
        lx,ly,lz = self.cell.lengths
        xy,xz,yz = self.cell.tilts
        fractional = x.copy()
        fractional[:,2] /= lz
        fractional[:,1] = (x[:,1]-yz*fractional[:,2])/ly
        fractional[:,0] = (x[:,0]-xy*fractional[:,1]-xz*fractional[:,2])/lx
        half = self.dt/2
        # Symmetric upper-triangular cell update: h_dot = piston * h.
        # Independent shear pistons disable tilt scaling with ly/lz.
        def shear(xy,xz,yz,lx,ly,lz):
            factor = exp(half/8*px)
            xz = factor*(factor*xz+half/4*(pxy*yz+pxz*lz))
            factor_y = exp(half/4*py)
            yz = factor_y*(factor_y*yz+half/2*pyz*lz)
            factor_x = exp(half/4*px)
            xy = factor_x*(factor_x*xy+half/2*pxy*ly)
            xz = factor*(factor*xz+half/4*(pxy*yz+pxz*lz))
            return xy,xz,yz
        xy,xz,yz = shear(xy,xz,yz,lx,ly,lz)
        lx,ly,lz = (length*exp(half*p) for length,p in zip((lx,ly,lz),(px,py,pz)))
        xy,xz,yz = shear(xy,xz,yz,lx,ly,lz)
        self.cell = Cell((lx,ly,lz),(xy,xz,yz))
        result = fractional @ self.cell.vectors
        if self.partial_dilation:
            selected = set(self.settings.dilate_particles)
            for i in range(self.count):
                if i not in selected:
                    result[i] = x[i]
        return result

    def advance(self, x, v, box, forces, mass, kinetic, virial, step):
        import numpy as np

        bath,*piston,piston_bath = self.rates
        piston_bath,piston = self._piston_bath(piston_bath,piston)
        self._set_targets(step)
        bath,scale = self._particle_bath(bath,2*kinetic)
        piston = self._piston_kick(piston,self._kinetic_tensor(v*scale,mass),virial,box)
        v = self._pressure_velocity(v*scale,piston)+self.dt/2*forces/mass
        x = self._remap(x,piston)+self.dt*v
        x = self._remap(x,piston)
        self.rates = _TriclinicRates(bath,*piston,piston_bath)
        # Keep box snapshots independent of the integrator's later cell updates.
        return x,v,np.array(self.cell.lengths)

    def finish(self, v, box, forces, mass, virial):
        bath,*piston,piston_bath = self.rates
        v = self._pressure_velocity(v+self.dt/2*forces/mass,piston)
        moments = self._kinetic_tensor(v,mass)
        piston = self._piston_kick(piston,moments,virial,box)
        bath,scale = self._particle_bath(bath,sum(moments[:3]))
        piston_bath,piston = self._piston_bath(piston_bath,piston)
        self.rates = _TriclinicRates(bath,*piston,piston_bath)
        if not all(map(isfinite,self.rates)):
            raise ValueError('triclinic NPT rates exceed the finite range')
        return v*scale

    def energy(self, physical, box):
        if self.partial_dilation or self.settings.final_temperature is not None or self.settings.final_pressure is not None:
            return None
        temperature = self.temperature
        if self.chained:
            bath = self.particle_chain.energy(temperature,
                _masses(self.settings.tchain,temperature,self.settings.tdamp,self.dof),self.dof)
            bath += self.piston_chain.energy(temperature,
                _masses(self.settings.pchain,temperature,self.settings.pdamp,1),self.piston_dof)
        else:
            bath = (.5*self.particle_mass*float(self.rates.particle_bath)**2+
                    self.dof*temperature*float(self.particle_coordinate)+
                    .5*self.bath_mass*float(self.rates.piston_bath)**2+self.piston_dof*temperature*float(self.piston_coordinate))
        kinetic = .5*self.piston_mass*sum(float(p)*float(p) for p in self.rates[1:7])
        return physical+self.pressure*prod(map(float,box))+kinetic+bath


class _StressIntegrator(_TriclinicIntegrator):
    """Reference-cell strain potential, with the same six symmetric cell rates."""

    def __init__(self, settings, count, dt, rates, start_step=0, chain_state=None, *, cell, dof=None):
        from .core import Cell

        self._stress_ready = False
        if not all(cell.periodic) or not 0 < cell.volume < float('inf'):
            raise ValueError('stress NPT requires a fully periodic cell with finite positive volume')
        reference = cell
        if chain_state is not None:
            saved = json.loads(chain_state)
            if (not isinstance(saved,dict) or not isinstance(saved.get('reference_cell'),dict)
                    or set(saved['reference_cell']) != {'lengths','tilts','periodic'}):
                raise ValueError('stress NPT restart requires its reference cell')
            reference = Cell(**saved.pop('reference_cell'))
            if not all(reference.periodic) or not 0 < reference.volume < float('inf'):
                raise ValueError('stress NPT reference cell must be fully periodic with finite volume')
            chain_state = json.dumps(saved,allow_nan=False)
        super().__init__(settings,count,dt,rates,start_step,chain_state,cell=cell,dof=dof)
        self._reference(reference)
        self._stress_ready = True

    def _reference(self, cell):
        import numpy as np

        self.reference_cell = cell
        xx,yy,zz,xy,xz,yz = self.settings.deviatoric
        stress = np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])
        # h contains lattice vectors as columns. At the reference shape,
        # h*Sigma*h.T = V0*deviatoric; subsequent forces follow strain work.
        inverse = np.linalg.inv(np.array(cell.vectors).T)
        self.sigma = cell.volume*(inverse @ stress @ inverse.T)
        if not np.isfinite(self.sigma).all():
            raise ValueError('reference stress exceeds the finite range')

    def _set_targets(self, step):
        super()._set_targets(step)
        reset = self.settings.reference_reset_steps
        if self._stress_ready and reset and step and step % reset == 0:
            self._reference(self.cell)

    @property
    def chain_state(self):
        saved = json.loads(super().chain_state)
        cell = self.reference_cell
        saved['reference_cell'] = dict(lengths=cell.lengths,tilts=cell.tilts,periodic=cell.periodic)
        return json.dumps(saved,allow_nan=False)

    def _strain_force(self):
        import numpy as np

        h = np.array(self.cell.vectors).T
        return h @ self.sigma @ h.T

    def _piston_kick(self, piston, moments, virial, box):
        kicked = super()._piston_kick(piston,moments,virial,box)
        external = self._strain_force()
        components = ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))
        return tuple(p-self.dt/2*float(external[i,j])/self.piston_mass if k in self.active_components else 0.
                     for k,(p,(i,j)) in enumerate(zip(kicked,components)))

    def energy(self, physical, box):
        if self.settings.reference_reset_steps:
            return None
        value = super().energy(physical,box)
        # U_strain = Tr(h*Sigma*h.T)/2. Its exact cell derivative is the
        # external piston force, including when the reference cell is tilted.
        return None if value is None else value+.5*float(self._strain_force().trace())

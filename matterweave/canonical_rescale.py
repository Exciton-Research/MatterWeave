"""Canonical stochastic velocity rescaling with absolute-step random draws."""

from dataclasses import dataclass,field,replace
from fractions import Fraction
from math import exp,expm1,isfinite
from random import Random
from typing import NamedTuple

from .brownian import _sqrt_ratio
from .kinetic_analysis import kinetic_analysis
from .region_kinetics import region_particle_ids
from .structure import _positive_integer

from .core import State
from .interactions import _number
from .temperature_rescale import TemperatureRescale


class CanonicalRescaleResponse(NamedTuple):
    state: object
    applied: bool
    target: object
    factor: float
    before: object
    after: object
    energy_removed: float
    gaussian: object
    chi_square: object


def _root(value):
    try:return _sqrt_ratio(value)
    except ValueError as exc:raise ValueError('canonical rescaling coefficient exceeds finite range') from exc


def _velocity(value):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('canonical rescaled velocity exceeds finite range') from exc
    if not isfinite(result):raise ValueError('canonical rescaled velocity exceeds finite range')
    return result


def _decay(ratio):
    if ratio>750:return Fraction(0),Fraction(1)
    if ratio<Fraction(1,2**53):return 1-ratio,ratio
    h=float(ratio)
    if h<.5:
        noise=Fraction(-expm1(-h));return 1-noise,noise
    carry=Fraction(exp(-h));return carry,1-carry


@dataclass(frozen=True)
class CanonicalVelocityRescale:
    """Apply the CSVR kinetic-energy transition after a completed timestep.

    Random draws depend on the seed and absolute completed step, so the
    regular physical checkpoint and model parameters suffice for restart.
    """
    temperature: object
    damping_time: float
    seed: int
    final_temperature: float = None
    ramp_steps: int = None
    start_step: int = 0
    particles: tuple = None
    region: object = None
    axes: tuple = (True,True,True)
    remove_com: bool = False
    extra_dof: float = 3.
    boltzmann: float = 1.
    parameters: tuple = ()
    max_atoms: int = 1000000
    step_offset: int = 0
    _control: object = field(init=False,repr=False,compare=False)
    protocol_absolute_steps=True
    updates_velocities_at_end=True
    requires_end_step_dt=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        _number(self.damping_time,'canonical rescaling damping time',positive=True);object.__setattr__(self,'seed',_positive_integer(self.seed,'canonical rescaling seed'))
        control=TemperatureRescale(self.temperature,final_temperature=self.final_temperature,
            ramp_steps=self.ramp_steps,start_step=self.start_step,particles=self.particles,
            region=self.region,axes=self.axes,remove_com=self.remove_com,extra_dof=self.extra_dof,
            boltzmann=self.boltzmann,parameters=self.parameters,max_atoms=self.max_atoms,
            step_offset=self.step_offset)
        for name in ('temperature','final_temperature','ramp_steps','start_step','particles','region','axes','remove_com','extra_dof','boltzmann','parameters','max_atoms','step_offset'):object.__setattr__(self,name,getattr(control,name))
        object.__setattr__(self,'damping_time',float(self.damping_time));object.__setattr__(self,'_control',control)

    def target(self,step):return self._control.target(step)

    def response(self,state,dt):return self._response_bias(state,dt)

    def _response_bias(self,state,dt,*,bias_provider=None):
        _number(dt,'canonical rescaling timestep',positive=True);ids=self._control._selector._selection(state)
        if self.region is not None and ids:ids=region_particle_ids(state,self.region,ids=ids,step=state.step+self.step_offset,max_atoms=self.max_atoms)
        options=dict(ids=ids,axes=self.axes,remove_com=self.remove_com,extra_dof=self.extra_dof,boltzmann=self.boltzmann,max_atoms=self.max_atoms)
        if bias_provider is not None:options['bias']=bias_provider(state,ids)
        before=kinetic_analysis(state,**options)
        if before.degrees_of_freedom<1:return CanonicalRescaleResponse(state,False,None,1.,before,before,0.,None,None)
        if not before.energy:raise ValueError('canonical rescaling requires nonzero current thermal energy')
        target=self.target(state.step+self.step_offset);rng=Random('matterweave-csvr/'+str(self.seed)+'/'+str(state.step+self.step_offset));gaussian=rng.gauss(0.,1.);dof=Fraction(before.degrees_of_freedom);chi=rng.gammavariate(float((dof-1)/2),2.) if dof>1 else 0.;carry,noise=_decay(Fraction(float(dt))/Fraction(self.damping_time));thermal=noise*Fraction(self.boltzmann)*Fraction(target)/2;first=Fraction(_root(carry*Fraction(before.energy)))+Fraction(_root(thermal))*Fraction(gaussian);energy=first*first+thermal*Fraction(chi);factor=_root(energy/Fraction(before.energy));velocities=list(state.velocities);chosen=set(before.ids);center=before.center_velocity if self.remove_com else (0.,)*3
        for i,pid in enumerate(state.ids):
            if pid in chosen:
                prescribed=options['bias'][i] if bias_provider is not None else (0.,)*3
                velocities[i]=tuple(_velocity(Fraction(float(b))+Fraction(float(c))+Fraction(factor)*Fraction(float(u))) if active else old for old,u,c,b,active in zip(state.velocities[i],before.thermal_velocities[i],center,prescribed,self.axes))
        current=replace(state,velocities=velocities);after=kinetic_analysis(current,**options)
        return CanonicalRescaleResponse(current,True,target,factor,before,after,before.energy-after.energy,gaussian,chi)

    def apply(self,state,*,dt):return self.response(state,dt).state

    def apply_arrays(self,positions,velocities,cell,step,*,masses=None,dt,types=None,charges=None):
        import numpy as np
        if masses is None:raise ValueError('canonical rescaling arrays require particle masses')
        mass=np.broadcast_to(np.asarray(masses,dtype=float).reshape(-1),(len(positions),));state=State(range(len(positions)),mass,positions,velocities,cell,step=step,types=types,charges=charges);result=self.apply(state,dt=dt)
        return velocities if result is state else np.asarray(result.velocities,dtype=float)

    def evaluate(self,state):return self._control.evaluate(state)

    def evaluate_with_virial(self,state):return self._control.evaluate_with_virial(state)

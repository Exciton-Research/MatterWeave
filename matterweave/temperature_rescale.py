"""Scheduled, bias-preserving end-of-step translational temperature control."""

from dataclasses import dataclass,field
from fractions import Fraction
from itertools import islice
from numbers import Integral
from typing import NamedTuple

from .core import Evaluation,State
from .expressions import RadialExpression
from .interactions import _number
from .kinetic_analysis import kinetic_analysis
from .momentum_control import MomentumControl
from .region_kinetics import region_particle_ids
from .structure import _positive_integer
from .temperature_scaling import temperature_rescaling


class TemperatureRescaleResponse(NamedTuple):
    state: object
    scheduled: bool
    applied: bool
    target: object
    effective_temperature: object
    factor: float
    before: object
    after: object
    energy_removed: float


@dataclass(frozen=True)
class TemperatureRescale:
    """Rescale selected thermal velocities after scheduled completed steps.

    Selection, degree counts and COM bias follow kinetic_analysis. The
    response reports energy removed at this action, without a heat ledger.
    """
    temperature: object
    every: int = 1
    window: float = 0.
    fraction: float = 1.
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
    _formula: object = field(init=False,repr=False,compare=False)
    _selector: object = field(init=False,repr=False,compare=False)
    protocol_absolute_steps=True
    updates_velocities_at_end=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        selector=MomentumControl(every=self.every,particles=self.particles,region=self.region,max_atoms=self.max_atoms,step_offset=self.step_offset);parameters=RadialExpression('0',self.parameters,coordinate='s').parameters;formula=None
        if isinstance(self.temperature,str):
            formula=RadialExpression(self.temperature,parameters,coordinate='s')
            if any(op=='rc' for op,args in formula.instructions):raise ValueError('temperature expressions do not define rc')
            if self.final_temperature is not None or self.ramp_steps is not None:raise ValueError('temperature expressions cannot also define a linear ramp')
        else:_number(self.temperature,'rescaling temperature',nonnegative=True);object.__setattr__(self,'temperature',float(self.temperature))
        if (self.final_temperature is None)!=(self.ramp_steps is None):raise ValueError('temperature ramps need both final_temperature and ramp_steps')
        if self.final_temperature is not None:
            _number(self.final_temperature,'final rescaling temperature',nonnegative=True);object.__setattr__(self,'final_temperature',float(self.final_temperature));object.__setattr__(self,'ramp_steps',_positive_integer(self.ramp_steps,'temperature ramp steps'))
        if isinstance(self.start_step,bool) or not isinstance(self.start_step,Integral) or self.start_step<0:raise ValueError('temperature start_step must be a nonnegative integer')
        _number(self.window,'temperature rescaling window',nonnegative=True);_number(self.fraction,'temperature rescaling fraction',positive=True)
        if self.fraction>1:raise ValueError('temperature rescaling fraction must be at most one')
        try:axes=tuple(islice(iter(self.axes),4))
        except TypeError as exc:raise ValueError('temperature axes need three zero/one flags') from exc
        if len(axes)!=3 or any(not isinstance(v,Integral) or v not in (0,1) for v in axes):raise ValueError('temperature axes need three zero/one flags')
        if type(self.remove_com) is not bool:raise ValueError('temperature remove_com must be a boolean')
        _number(self.extra_dof,'temperature extra degrees of freedom');_number(self.boltzmann,'temperature Boltzmann constant',positive=True)
        for name in ('every','particles','region','max_atoms'):object.__setattr__(self,name,getattr(selector,name))
        for name in ('window','fraction','extra_dof','boltzmann'):object.__setattr__(self,name,float(getattr(self,name)))
        object.__setattr__(self,'axes',tuple(map(bool,axes)));object.__setattr__(self,'start_step',int(self.start_step));object.__setattr__(self,'parameters',parameters);object.__setattr__(self,'_formula',formula);object.__setattr__(self,'_selector',selector)

    def target(self,step):
        if type(step) is not int or step<0:raise ValueError('temperature control requires a nonnegative integer step')
        elapsed=step-self.start_step
        if self._formula is not None:
            try:value=self._formula.at(float(elapsed),0.,differentiate=False)[0]
            except OverflowError as exc:raise ValueError('temperature expression step exceeds the finite range') from exc
            _number(value,'rescaling temperature expression',nonnegative=True);return value
        if self.final_temperature is None:return self.temperature
        weight=Fraction(min(max(elapsed,0),self.ramp_steps),self.ramp_steps)
        return float((1-weight)*Fraction(self.temperature)+weight*Fraction(self.final_temperature))

    def response(self,state):return self._response_fraction(state,Fraction(self.fraction))

    def _response_fraction(self,state,weight,*,bias_provider=None):
        ids=self._selector._selection(state)
        if (state.step+self.step_offset)%self.every:return TemperatureRescaleResponse(state,False,False,None,None,1.,None,None,0.)
        if self.region is not None and ids:ids=region_particle_ids(state,self.region,ids=ids,step=state.step+self.step_offset,max_atoms=self.max_atoms)
        options=dict(ids=ids,axes=self.axes,remove_com=self.remove_com,extra_dof=self.extra_dof,boltzmann=self.boltzmann,max_atoms=self.max_atoms)
        if bias_provider is not None:options['bias']=bias_provider(state,ids)
        before=kinetic_analysis(state,**options)
        if before.degrees_of_freedom<1:return TemperatureRescaleResponse(state,True,False,None,None,1.,before,before,0.)
        if not before.temperature:raise ValueError('scheduled temperature rescaling requires nonzero current temperature')
        target=self.target(state.step+self.step_offset);current=Fraction(before.temperature)
        if abs(current-Fraction(target))<=Fraction(self.window):return TemperatureRescaleResponse(state,True,False,target,before.temperature,1.,before,before,0.)
        value=(1-weight)*current+weight*Fraction(target)
        if value<0:raise ValueError('temperature coupling would make thermal temperature negative')
        try:effective=float(value)
        except OverflowError as exc:raise ValueError('coupled thermal temperature exceeds the finite range') from exc
        _number(effective,'coupled thermal temperature',nonnegative=True);result=temperature_rescaling(state,effective,**options)
        return TemperatureRescaleResponse(result.state,True,True,target,effective,result.factor,before,result.after,before.energy-result.after.energy)

    def apply(self,state):return self.response(state).state

    def apply_arrays(self,positions,velocities,cell,step,*,masses=None):
        import numpy as np
        if masses is None:raise ValueError('temperature rescaling arrays require particle masses')
        mass=np.broadcast_to(np.asarray(masses,dtype=float).reshape(-1),(len(positions),));state=State(range(len(positions)),mass,positions,velocities,cell,step=step);result=self.apply(state)
        return velocities if result is state else np.asarray(result.velocities,dtype=float)

    def evaluate(self,state):
        self._selector._selection(state)
        return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._selector._selection(state)
        return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)

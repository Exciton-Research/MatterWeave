"""Scheduled scalar and particle HEX rates using the active integration timestep."""

from dataclasses import dataclass,field
from numbers import Integral
from typing import NamedTuple

from .core import Evaluation,State
from .expressions import RadialExpression
from .heat_exchange import heat_rate_exchange
from .interactions import _number
from .momentum_control import MomentumControl
from .particle_heat import particle_heat_rate_exchange
from .region_kinetics import region_particle_ids
from .structure import _positive_integer
from .velocity_initialization import _position


class HeatDriveResponse(NamedTuple):
    state: object
    scheduled: bool
    exchange: object


@dataclass(frozen=True)
class HeatDrive:
    """Apply rate*every*dt after scheduled completed absolute steps.

    particle=True uses source atom-style HEX scales with the common group
    thermal-energy denominator. Its measured heat need not equal the sum
    of the supplied per-particle event energies.
    """
    rate: object
    every: int = 1
    particle: bool = False
    particles: tuple = None
    region: object = None
    dimension: int = 3
    parameters: tuple = ()
    max_atoms: int = 1000000
    max_operations: int = 10000000
    step_offset: int = 0
    _formula: object = field(init=False,repr=False,compare=False)
    _selector: object = field(init=False,repr=False,compare=False)
    protocol_absolute_steps=True
    updates_velocities_at_end=True
    requires_end_step_dt=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        selector=MomentumControl(every=self.every,particles=self.particles,region=self.region,max_atoms=self.max_atoms,step_offset=self.step_offset)
        if type(self.particle) is not bool:raise ValueError('heat particle flag must be boolean')
        if isinstance(self.dimension,bool) or not isinstance(self.dimension,Integral) or self.dimension not in (2,3):raise ValueError('heat dimension must be two or three')
        inputs=('x','y','z','xu','yu','zu','vx','vy','vz','id','type','mass','q') if self.particle else ();parameters=RadialExpression('0',self.parameters,coordinate='s',inputs=inputs).parameters;formula=None
        if isinstance(self.rate,str):
            formula=RadialExpression(self.rate,parameters,coordinate='s',inputs=inputs)
            if any(op=='rc' for op,args in formula.instructions):raise ValueError('heat rate expressions do not define rc')
        else:_number(self.rate,'heat rate');object.__setattr__(self,'rate',float(self.rate))
        for name in ('every','particles','region','max_atoms'):object.__setattr__(self,name,getattr(selector,name))
        object.__setattr__(self,'dimension',int(self.dimension));object.__setattr__(self,'parameters',parameters);object.__setattr__(self,'_formula',formula);object.__setattr__(self,'_selector',selector);object.__setattr__(self,'max_operations',_positive_integer(self.max_operations,'max_operations'))

    def _rate(self,state,index=None):
        if self._formula is None:return self.rate
        try:step=float(state.step+self.step_offset) if any(op=='r' for op,args in self._formula.instructions) else 0.
        except OverflowError as exc:raise ValueError('heat expression step exceeds the finite range') from exc
        variables={}
        if index is not None:
            names={args for op,args in self._formula.instructions if op=='input'};point=state.positions[index];wrapped=_position(state,index,True) if names.intersection(('x','y','z')) else point;variables.update(zip(('x','y','z'),wrapped));variables.update(zip(('xu','yu','zu'),point));variables.update(zip(('vx','vy','vz'),state.velocities[index]));variables.update(id=state.ids[index],type=state.types[index],mass=state.masses[index],q=state.charges[index])
        return self._formula.at(step,0.,differentiate=False,variables=variables)[0]

    def response(self,state,dt):
        _number(dt,'heat timestep',positive=True);ids=self._selector._selection(state)
        if (state.step+self.step_offset)%self.every:return HeatDriveResponse(state,False,None)
        if self.region is not None and ids:ids=region_particle_ids(state,self.region,ids=ids,step=state.step+self.step_offset,max_atoms=self.max_atoms)
        cost=len(self._formula.instructions) if self._formula is not None else 0
        if cost*(len(ids) if self.particle else 1)>self.max_operations:raise ValueError('heat rate expression work exceeds max_operations')
        options=dict(every=self.every,ids=ids,dimension=self.dimension,max_atoms=self.max_atoms)
        if self.particle:
            selected=set(ids);rates=tuple(self._rate(state,i) if pid in selected else 0. for i,pid in enumerate(state.ids));result=particle_heat_rate_exchange(state,rates,dt,**options)
        else:result=heat_rate_exchange(state,self._rate(state),dt,**options)
        return HeatDriveResponse(result.state,True,result)

    def apply(self,state,*,dt):return self.response(state,dt).state

    def apply_arrays(self,positions,velocities,cell,step,*,masses=None,dt,types=None,charges=None):
        import numpy as np
        if masses is None:raise ValueError('heat drive arrays require particle masses')
        mass=np.broadcast_to(np.asarray(masses,dtype=float).reshape(-1),(len(positions),));state=State(range(len(positions)),mass,positions,velocities,cell,step=step,types=types,charges=charges);result=self.apply(state,dt=dt)
        return velocities if result is state else np.asarray(result.velocities,dtype=float)

    def evaluate(self,state):
        self._selector._selection(state)
        return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._selector._selection(state)
        return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)

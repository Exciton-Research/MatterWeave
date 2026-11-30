"""Scheduled end-of-step velocity reversal inside a prescribed region volume."""

from dataclasses import dataclass,replace
from itertools import islice
from numbers import Integral
from types import SimpleNamespace

from .core import Evaluation
from .region_kinetics import region_particle_ids
from .regions import region_from_spec,region_spec
from .structure import _positive_integer


@dataclass(frozen=True)
class OneWayGate:
    """Reverse a wrong-sign center-velocity component after a completed step."""
    region: object
    direction: str = 'x'
    every: int = 1
    particles: tuple = None
    max_atoms: int = 1000000
    step_offset: int = 0
    protocol_absolute_steps=True
    updates_velocities_at_end=True
    dynamics_only=True

    def __post_init__(self):
        region=region_from_spec(self.region) if isinstance(self.region,dict) else self.region;region_spec(region)
        if not isinstance(self.direction,str) or self.direction.lower() not in ('x','y','z','-x','-y','-z'):raise ValueError('one-way direction must be x, y, z, -x, -y or -z')
        if type(self.step_offset) is not int or self.step_offset<0:raise ValueError('one-way step_offset must be a nonnegative integer')
        limit=_positive_integer(self.max_atoms,'max_atoms');ids=self.particles
        if ids is not None:
            try:ids=tuple(islice(iter(ids),limit+1))
            except TypeError as exc:raise ValueError('one-way particles require integer IDs') from exc
            if len(ids)>limit or any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=len(ids):raise ValueError('one-way particles need distinct integer IDs within max_atoms')
            ids=tuple(sorted(map(int,ids)))
        object.__setattr__(self,'region',region);object.__setattr__(self,'direction',self.direction.lower());object.__setattr__(self,'every',_positive_integer(self.every,'one-way interval'));object.__setattr__(self,'particles',ids);object.__setattr__(self,'max_atoms',limit)

    def _selection(self,state):
        if type(state.step) is not int or state.step<0:raise ValueError('one-way gates require a nonnegative integer step')
        if len(state.ids)>self.max_atoms:raise ValueError('one-way owner count exceeds max_atoms')
        selected=set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):raise ValueError('one-way selection contains missing particle IDs')
        return selected

    def _indices(self,state):
        selected=self._selection(state)
        if (state.step+self.step_offset)%self.every:return ()
        active=set(region_particle_ids(state,self.region,ids=selected,step=state.step+self.step_offset,max_atoms=self.max_atoms));axis='xyz'.index(self.direction[-1]);sign=-1 if self.direction.startswith('-') else 1
        return tuple(i for i,pid in enumerate(state.ids) if pid in active and sign*state.velocities[i][axis]<0.)

    def apply(self,state):
        indices=self._indices(state)
        if not indices:return state
        axis='xyz'.index(self.direction[-1]);velocities=list(map(list,state.velocities))
        for i in indices:velocities[i][axis]=-velocities[i][axis]
        return replace(state,velocities=velocities)

    def apply_arrays(self,positions,velocities,cell,step,*,masses=None):
        view=SimpleNamespace(ids=tuple(range(len(positions))),positions=positions,velocities=velocities,cell=cell,step=step);indices=self._indices(view)
        if not indices:return velocities
        result=velocities.copy();axis='xyz'.index(self.direction[-1])
        for i in indices:result[i,axis]=-result[i,axis]
        return result

    def evaluate(self,state):
        self._selection(state)
        return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._selection(state)
        return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)


def end_step_state(state,potentials,*,dt=None,evaluation=None):
    for potential in potentials:
        if getattr(potential,'updates_cell_at_end',False):
            state=potential.apply(state,evaluation=evaluation,dt=dt)
        elif getattr(potential,'updates_velocities_at_end',False):
            state=potential.apply(state,dt=dt) if getattr(potential,'requires_end_step_dt',False) else potential.apply(state)
    return state

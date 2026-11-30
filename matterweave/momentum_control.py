"""Scheduled end-of-step removal of collective center momentum."""

from dataclasses import dataclass
from itertools import islice
from numbers import Integral

from .core import Evaluation,State
from .interactions import _number
from .momentum import momentum_correction
from .region_kinetics import region_particle_ids
from .regions import region_from_spec,region_spec
from .structure import _positive_integer


@dataclass(frozen=True)
class MomentumControl:
    """Apply the snapshot momentum correction on scheduled absolute steps.

    Finite-particle intrinsic spin is preserved. rescale restores selected
    translational kinetic energy when a nonzero corrected field remains.
    """
    every: int = 1
    linear: tuple = (True,True,True)
    angular: bool = False
    rescale: bool = False
    particles: tuple = None
    region: object = None
    eigen_tolerance: float = 1e-12
    max_atoms: int = 1000000
    step_offset: int = 0
    protocol_absolute_steps=True
    updates_velocities_at_end=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        if type(self.step_offset) is not int or self.step_offset<0:raise ValueError('momentum step_offset must be a nonnegative integer')
        try:linear=tuple(islice(iter(self.linear),4))
        except TypeError as exc:raise ValueError('momentum control needs three linear flags') from exc
        if len(linear)!=3 or any(not isinstance(v,Integral) or v not in (0,1) for v in linear):raise ValueError('momentum control linear flags must be booleans or integer zero/one values')
        if type(self.angular) is not bool or type(self.rescale) is not bool:raise ValueError('momentum control angular and rescale flags must be booleans')
        _number(self.eigen_tolerance,'momentum control relative eigenvalue tolerance',nonnegative=True)
        if self.eigen_tolerance>=1:raise ValueError('momentum control relative eigenvalue tolerance must be below one')
        limit=_positive_integer(self.max_atoms,'max_atoms');ids=self.particles
        if ids is not None:
            try:ids=tuple(islice(iter(ids),limit+1))
            except TypeError as exc:raise ValueError('momentum control particles need integer IDs') from exc
            if len(ids)>limit or any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=len(ids):raise ValueError('momentum control particles need distinct integer IDs within max_atoms')
            ids=tuple(sorted(map(int,ids)))
        region=region_from_spec(self.region) if isinstance(self.region,dict) else self.region
        if region is not None:region_spec(region)
        object.__setattr__(self,'every',_positive_integer(self.every,'momentum control interval'));object.__setattr__(self,'linear',tuple(map(bool,linear)));object.__setattr__(self,'particles',ids);object.__setattr__(self,'region',region);object.__setattr__(self,'eigen_tolerance',float(self.eigen_tolerance));object.__setattr__(self,'max_atoms',limit)

    def _selection(self,state):
        if type(state.step) is not int or state.step<0:raise ValueError('momentum control requires a nonnegative integer step')
        if len(state.ids)>self.max_atoms:raise ValueError('momentum control owner count exceeds max_atoms')
        ids=tuple(sorted(state.ids)) if self.particles is None else self.particles
        if not set(ids).issubset(state.ids):raise ValueError('momentum control selection contains missing particle IDs')
        return ids

    def apply(self,state):
        ids=self._selection(state)
        if (state.step+self.step_offset)%self.every or not ids:return state
        if self.region is not None:ids=region_particle_ids(state,self.region,ids=ids,step=state.step+self.step_offset,max_atoms=self.max_atoms)
        return momentum_correction(state,ids=ids,linear=self.linear,angular=self.angular,
            rescale=self.rescale,eigen_tolerance=self.eigen_tolerance,max_atoms=self.max_atoms).state

    def apply_arrays(self,positions,velocities,cell,step,*,masses=None):
        import numpy as np
        if masses is None:raise ValueError('momentum control arrays require particle masses')
        mass=np.broadcast_to(np.asarray(masses,dtype=float).reshape(-1),(len(positions),));state=State(range(len(positions)),mass,positions,velocities,cell,step=step);result=self.apply(state)
        return velocities if result is state else np.asarray(result.velocities,dtype=float)

    def evaluate(self,state):
        self._selection(state)
        return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._selection(state)
        return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)

"""Ordered replacement of selected translational force components."""

from dataclasses import dataclass,field
from itertools import islice

from .core import Evaluation,vector
from .cundall_damping import _rounded as _products
from .interactions import _number
from .region_kinetics import region_particle_ids
from .torque_override import TorqueOverride


def _rounded(terms,quantity):return _products(terms,quantity,prefix='force override')


def _forces(values,count):
    if values is None:return ((0.,)*3,)*count
    try:
        rows=tuple(islice(iter(values),count+1))
        if len(rows)!=count:raise ValueError('force override requires one force vector per particle')
        rows=tuple(tuple(islice(iter(row),4)) for row in rows)
        for row in rows:
            for value in row:_number(value,'original force')
        return tuple(map(vector,rows))
    except TypeError as exc:raise ValueError('force override requires force vectors') from exc


@dataclass(frozen=True)
class ForceOverrideResponse:
    """Replaced forces, active IDs, original/resulting totals and work change."""
    forces: tuple
    ids: tuple
    original_force: tuple
    resulting_force: tuple
    force_change: tuple
    mechanical_power_change: float


@dataclass(frozen=True)
class ForceOverride:
    """Replace numeric/expression force components; None preserves a component.

    Source setforce semantics in an ordered native force sequence. Any
    particle shape is allowed. No potential energy or virial is supplied.
    """
    force: tuple
    particles: tuple = None
    region: object = None
    parameters: tuple = ()
    max_atoms: int = 1000000
    max_operations: int = 10000000
    _field: object = field(init=False,repr=False,compare=False)

    dynamics_only=True
    velocity_dependent=True
    force_modifier=True

    def __post_init__(self):
        try:helper=TorqueOverride(self.force,particles=self.particles,region=self.region,parameters=self.parameters,max_atoms=self.max_atoms,max_operations=self.max_operations)
        except ValueError as exc:raise ValueError('force override: '+str(exc).replace('torque','force')) from exc
        object.__setattr__(self,'force',helper.torque);object.__setattr__(self,'_field',helper._field)
        for name in ('particles','region','parameters','max_atoms','max_operations'):object.__setattr__(self,name,getattr(helper,name))

    def _arrays(self,state,forces):
        if len(state.ids)>self.max_atoms:raise ValueError('force override particle count exceeds max_atoms')
        selected=set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):raise ValueError('force override selection contains missing particle IDs')
        if self.region is not None:selected=set(region_particle_ids(state,self.region,ids=selected,max_atoms=self.max_atoms))
        cost=3+sum(len(f.instructions) for f in self._field._formulas if f is not None)
        if len(selected)*cost>self.max_operations:raise ValueError('force override work exceeds max_operations')
        old=_forces(forces,len(state.ids));new=list(old)
        for i,pid in enumerate(state.ids):
            if pid in selected:new[i]=tuple(v if setting is not None else previous for setting,v,previous in zip(self.force,self._field._values(state,i),old[i]))
        return old,tuple(new),tuple(pid for pid in state.ids if pid in selected)

    def apply(self,state,forces=None):
        """Return replacement arrays and explicit extensive diagnostics."""
        old,new,selected=self._arrays(state,forces);chosen=set(selected);indices=tuple(i for i,pid in enumerate(state.ids) if pid in chosen);before=tuple(_rounded(((old[i][k],) for i in indices),'original force') for k in range(3));after=tuple(_rounded(((new[i][k],) for i in indices),'resulting force') for k in range(3));change=tuple(_rounded((values for i in indices for values in ((new[i][k],),(-old[i][k],))),'force change') for k in range(3));power=_rounded((values for i in indices for a,b,v in zip(new[i],old[i],state.velocities[i]) for values in ((a,v),(-b,v))),'mechanical power change')
        return ForceOverrideResponse(new,selected,before,after,change,power)

    def _modify_forces(self,state,forces,torques):
        old,new,selected=self._arrays(state,forces)
        return new,torques

    def evaluate(self,state):
        old,new,selected=self._arrays(state,None)
        return Evaluation(0.,new)

    def evaluate_with_virial(self,state):
        old,new,selected=self._arrays(state,None)
        return Evaluation(0.,new,(0.,)*6)

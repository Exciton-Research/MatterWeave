"""Ordered replacement of selected intrinsic torque components."""

from dataclasses import dataclass,field
from itertools import islice

from .core import Evaluation,vector
from .cundall_damping import _rounded as _products
from .interactions import _number
from .intrinsic_torque import IntrinsicTorque
from .region_kinetics import region_particle_ids


def _rounded(terms,quantity):return _products(terms,quantity,prefix='torque override')


def _torques(values,count):
    if values is None:return ((0.,)*3,)*count
    try:
        rows=tuple(islice(iter(values),count+1))
        if len(rows)!=count:raise ValueError('torque override requires one torque vector per particle')
        rows=tuple(tuple(islice(iter(row),4)) for row in rows)
        for row in rows:
            for value in row:_number(value,'original torque')
        return tuple(map(vector,rows))
    except TypeError as exc:raise ValueError('torque override requires torque vectors') from exc


@dataclass(frozen=True)
class TorqueOverrideResponse:
    """Replaced torques, active IDs, original/resulting totals and work change."""
    torques: tuple
    ids: tuple
    original_torque: tuple
    resulting_torque: tuple
    torque_change: tuple
    mechanical_power_change: float


@dataclass(frozen=True)
class TorqueOverride:
    """Replace numeric/expression components; None preserves a component.

    An ordered force modifier with source settorque/atom conventions.
    Apply acts on supplied full-State-order torque vectors explicitly.
    In a native sequence only preceding torque contributions are replaced.
    """
    torque: tuple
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
        try:values=tuple(islice(iter(self.torque),4))
        except TypeError as exc:raise ValueError('torque override requires three components') from exc
        if len(values)!=3:raise ValueError('torque override requires three components')
        helper=IntrinsicTorque(tuple(0. if v is None else v for v in values),particles=self.particles,region=self.region,parameters=self.parameters,max_atoms=self.max_atoms,max_operations=self.max_operations)
        object.__setattr__(self,'torque',tuple(None if v is None else h for v,h in zip(values,helper.torque)));object.__setattr__(self,'_field',helper)
        for name in ('particles','region','parameters','max_atoms','max_operations'):object.__setattr__(self,name,getattr(helper,name))

    def _arrays(self,state,torques):
        if len(state.ids)>self.max_atoms:raise ValueError('torque override particle count exceeds max_atoms')
        selected=set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):raise ValueError('torque override selection contains missing particle IDs')
        if self.region is not None:selected=set(region_particle_ids(state,self.region,ids=selected,max_atoms=self.max_atoms))
        cost=3+sum(len(f.instructions) for f in self._field._formulas if f is not None)
        if len(selected)*cost>self.max_operations:raise ValueError('torque override work exceeds max_operations')
        old=_torques(torques,len(state.ids));new=list(old)
        for i,pid in enumerate(state.ids):
            finite=state.radii is not None or state.semiaxes is not None and any(state.semiaxes[i])
            if any(old[i]) and not finite:raise ValueError('point particles cannot carry an intrinsic torque')
            if pid in selected:
                values=self._field._values(state,i);new[i]=tuple(v if setting is not None else previous for setting,v,previous in zip(self.torque,values,old[i]))
                if any(new[i]) and not finite:raise ValueError('torque override requires selected finite-size particles')
        return old,tuple(new),tuple(pid for pid in state.ids if pid in selected)

    def apply(self,state,torques=None):
        """Return replacement arrays and explicit extensive diagnostics."""
        old,new,selected=self._arrays(state,torques);chosen=set(selected);indices=tuple(i for i,pid in enumerate(state.ids) if pid in chosen);before=tuple(_rounded(((old[i][k],) for i in indices),'original torque') for k in range(3));after=tuple(_rounded(((new[i][k],) for i in indices),'resulting torque') for k in range(3));change=tuple(_rounded((values for i in indices for values in ((new[i][k],),(-old[i][k],))),'torque change') for k in range(3));omega=state.spin_angular_velocities or ((0.,)*3,)*len(state.ids);power=_rounded((values for i in indices for a,b,w in zip(new[i],old[i],omega[i]) for values in ((a,w),(-b,w))),'mechanical power change')
        return TorqueOverrideResponse(new,selected,before,after,change,power)

    def _modify_forces(self,state,forces,torques):
        old,new,selected=self._arrays(state,torques)
        return forces,new if torques is not None or state.radii is not None or state.semiaxes is not None else None

    def evaluate(self,state):
        forces=((0.,)*3,)*len(state.ids);forces,torques=self._modify_forces(state,forces,None)
        return Evaluation(0.,tuple(map(vector,forces)),torques=torques)

    def evaluate_with_virial(self,state):
        result=self.evaluate(state)
        return Evaluation(0.,result.forces,(0.,)*6,torques=result.torques)

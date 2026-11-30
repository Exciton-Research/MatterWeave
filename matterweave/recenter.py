"""Mass-center coordinate control after drift, before force evaluation."""

from dataclasses import dataclass,replace
from fractions import Fraction
from itertools import islice
from math import hypot,isfinite

from .core import Evaluation,State
from .gyration_spring import _particles
from .interactions import _number
from .region_kinetics import region_particle_ids
from .regions import region_from_spec,region_spec
from .structure import _positive_integer


def _finite(value,label):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('recenter '+label+' exceeds finite range') from exc
    if not isfinite(result):raise ValueError('recenter '+label+' exceeds finite range')
    return result


@dataclass(frozen=True)
class RecenterResponse:
    state: State
    ids: tuple
    shifted_ids: tuple
    center: tuple
    target: tuple
    displacement: tuple
    distance: float


@dataclass(frozen=True)
class Recenter:
    target: tuple
    particles: tuple = None
    shift_particles: tuple = None
    units: str = 'box'
    lattice_spacing: tuple = (1.,1.,1.)
    reference_center: tuple = None
    region: object = None
    max_atoms: int = 1000000
    step_offset: int = 0
    protocol_absolute_steps=True
    moves_positions_before_force=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        try:target=tuple(islice(iter(self.target),4));spacing=tuple(islice(iter(self.lattice_spacing),4));reference=None if self.reference_center is None else tuple(islice(iter(self.reference_center),4))
        except TypeError as exc:raise ValueError('recenter requires three target, spacing and reference coordinates') from exc
        if len(target)!=3 or len(spacing)!=3 or (reference is not None and len(reference)!=3):raise ValueError('recenter requires three target, spacing and reference coordinates')
        for value in target:
            if value is not None and value!='initial':_number(value,'recenter target')
        for value in spacing:_number(value,'recenter lattice spacing',positive=True)
        if reference is not None:
            for value in reference:_number(value,'recenter reference center')
        if any(value=='initial' for value in target) and reference is None:raise ValueError('initial recenter targets require reference_center or Recenter.from_state')
        if self.units not in ('box','lattice','fraction'):raise ValueError('recenter units must be box, lattice or fraction')
        if type(self.step_offset) is not int or self.step_offset<0:raise ValueError('recenter step_offset must be a nonnegative integer')
        limit=_positive_integer(self.max_atoms,'max_atoms');region=region_from_spec(self.region) if isinstance(self.region,dict) else self.region
        if region is not None:region_spec(region)
        object.__setattr__(self,'target',tuple(value if value is None or value=='initial' else float(value) for value in target));object.__setattr__(self,'lattice_spacing',tuple(map(float,spacing)));object.__setattr__(self,'reference_center',None if reference is None else tuple(map(float,reference)));object.__setattr__(self,'particles',_particles(self.particles,limit));object.__setattr__(self,'shift_particles',_particles(self.shift_particles,limit));object.__setattr__(self,'region',region);object.__setattr__(self,'max_atoms',limit)

    def _ids(self,state):
        if len(state.ids)>self.max_atoms:raise ValueError('recenter owner count exceeds max_atoms')
        if type(state.step) is not int or state.step<0:raise ValueError('recenter requires a nonnegative integer step')
        all_ids=set(state.ids);ids=tuple(sorted(all_ids)) if self.particles is None else self.particles
        if not set(ids).issubset(all_ids) or (self.shift_particles is not None and not set(self.shift_particles).issubset(all_ids)):raise ValueError('recenter selection contains missing owner IDs')
        return region_particle_ids(state,self.region,ids=ids,step=state.step+self.step_offset,max_atoms=self.max_atoms) if self.region is not None else ids

    def _center(self,state,ids):
        selected=set(ids);indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected);total=sum((Fraction(state.masses[i]) for i in indices),Fraction(0))
        return tuple(sum((Fraction(state.masses[i])*Fraction(state.positions[i][k]) for i in indices),Fraction(0))/total for k in range(3))

    @classmethod
    def from_state(cls,state,target=('initial','initial','initial'),**options):
        probe=cls((None,)*3,**options);ids=probe._ids(state)
        if not ids:raise ValueError('cannot capture an initial recenter target from an empty group')
        center=tuple(_finite(v,'reference center') for v in probe._center(state,ids));return cls(target,reference_center=center,**options)

    def response(self,state):
        ids=self._ids(state)
        if not ids:return RecenterResponse(state,(),(),(0.,)*3,(0.,)*3,(0.,)*3,0.)
        chosen=ids if self.shift_particles is None else self.shift_particles;center=self._center(state,ids);bounds=None
        if self.units=='fraction':
            if state.cell is None:raise ValueError('fractional recenter targets require a cell')
            lx,ly,lz=state.cell.lengths;xy,xz,yz=state.cell.tilts;bounds=((min(Fraction(0),Fraction(xy),Fraction(xz),Fraction(xy)+Fraction(xz)),Fraction(lx)+max(Fraction(0),Fraction(xy),Fraction(xz),Fraction(xy)+Fraction(xz))),(min(Fraction(0),Fraction(yz)),Fraction(ly)+max(Fraction(0),Fraction(yz))),(Fraction(0),Fraction(lz)))
        desired=[]
        for k,value in enumerate(self.target):
            if value is None:actual=center[k]
            elif value=='initial':actual=Fraction(self.reference_center[k])
            elif self.units=='fraction':actual=bounds[k][0]+Fraction(value)*(bounds[k][1]-bounds[k][0])
            elif self.units=='lattice':actual=Fraction(value)*Fraction(self.lattice_spacing[k])
            else:actual=Fraction(value)
            desired.append(actual)
        exact=tuple(a-b for a,b in zip(desired,center));shift=tuple(_finite(v,'displacement') for v in exact);selected=set(chosen);positions=tuple(tuple(_finite(Fraction(x)+delta,'coordinate') for x,delta in zip(row,exact)) if pid in selected else row for pid,row in zip(state.ids,state.positions));result=replace(state,positions=positions) if positions!=state.positions else state
        distance=hypot(*shift)
        if not isfinite(distance):raise ValueError('recenter displacement magnitude exceeds finite range')
        return RecenterResponse(result,tuple(ids),tuple(chosen),tuple(_finite(v,'center') for v in center),tuple(_finite(v,'target') for v in desired),shift,distance)

    def apply(self,state):return self.response(state).state

    def move(self,state):return self.apply(state)

    def move_arrays(self,positions,velocities,cell,*,masses=None,step=0):
        import numpy as np
        if masses is None:raise ValueError('recenter arrays require particle masses')
        mass=np.broadcast_to(np.asarray(masses,dtype=float).reshape(-1),(len(positions),));state=State(range(len(positions)),mass,positions,velocities,cell,step=step);result=self.move(state);return (positions if result is state else np.asarray(result.positions,dtype=float)),velocities

    def evaluate(self,state):
        self._ids(state);return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._ids(state);return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)

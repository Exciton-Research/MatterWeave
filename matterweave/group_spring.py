"""Radial springs tethering or coupling unwrapped group mass centers."""

from dataclasses import dataclass
from itertools import islice
from math import copysign,fsum,hypot,isfinite

from .core import Evaluation
from .gyration_spring import _particles
from .interactions import _number
from .mass_means import mass_mean,_ratio
from .mass_rotation import _product,_sum
from .potentials import _VirialPotential
from .structure import _positive_integer


def _frame(state,selection,limit):
    lookup={pid:i for i,pid in enumerate(state.ids)};ids=state.ids if selection is None else selection
    if len(ids)>limit:raise ValueError('group spring selection exceeds max_atoms')
    if any(pid not in lookup for pid in ids):raise ValueError('group spring contains missing particle IDs')
    indices=tuple(lookup[pid] for pid in sorted(ids))
    if not indices:return indices,(),(0.,)*3,(0.,)*3,()
    masses=tuple(state.masses[i] for i in indices);anchor=state.positions[max(indices,key=lambda i:(state.masses[i],-state.ids[i]))];rows=tuple(tuple(v-a for v,a in zip(state.positions[i],anchor)) for i in indices)
    if not all(isfinite(v) for row in rows for v in row):anchor=(0.,)*3;rows=tuple(state.positions[i] for i in indices)
    offset=mass_mean(rows,masses)
    try:total=fsum(masses)
    except OverflowError:total=None
    scale=max(masses);denominator=(total,) if total is not None and isfinite(total) else (scale,fsum(m/scale for m in masses))
    return indices,masses,anchor,offset,denominator


@dataclass(frozen=True)
class GroupSpringResponse:
    """Energy, projected distance, extension and source-style force vector.

    force is the ideal total transfer onto the first group, before any
    overlap with the second. radial_force is its norm signed by extension.
    """
    energy: float
    distance: float
    extension: float
    force: tuple
    radial_force: float


@dataclass(frozen=True)
class GroupSpring(_VirialPotential):
    """U=K*(distance-rest_length)**2/2 about group mass centers.

    With second_particles=None, point is a fixed world anchor. Otherwise
    it is the preferred second-minus-first displacement. None components
    exclude axes from distance and force. Current masses are used on each
    call. The true distance is used without the source 1e-10 floor.
    """
    stiffness: float
    point: tuple = (0.,0.,0.)
    rest_length: float = 0.
    particles: tuple = None
    second_particles: tuple = None
    virial_mode: str = 'none'
    max_atoms: int = 1000000

    def __post_init__(self):
        _number(self.stiffness,'group spring stiffness');_number(self.rest_length,'group spring rest length',nonnegative=True);limit=_positive_integer(self.max_atoms,'max_atoms')
        try:point=tuple(islice(iter(self.point),4))
        except TypeError as exc:raise ValueError('group spring point requires three numbers or None') from exc
        if len(point)!=3:raise ValueError('group spring point requires three numbers or None')
        for value in point:
            if value is not None:_number(value,'group spring point coordinate')
        if self.virial_mode not in ('none','position'):raise ValueError('group spring virial_mode must be none or position')
        object.__setattr__(self,'stiffness',float(self.stiffness));object.__setattr__(self,'rest_length',float(self.rest_length));object.__setattr__(self,'point',tuple(None if value is None else float(value) for value in point));object.__setattr__(self,'max_atoms',limit)
        for name in ('particles','second_particles'):object.__setattr__(self,name,_particles(getattr(self,name),limit))

    def _measure(self,state):
        first=_frame(state,self.particles,self.max_atoms);second=_frame(state,self.second_particles,self.max_atoms) if self.second_particles is not None else None
        if not first[0] or (second is not None and not second[0]):return first,second,(0.,)*3,0.,0.,0.,False
        if second is None:delta=tuple(_sum((a,b,-p)) if p is not None else 0. for a,b,p in zip(first[2],first[3],self.point))
        else:delta=tuple(_sum((a,-b,c,-d,-p)) if p is not None else 0. for a,b,c,d,p in zip(second[2],first[2],second[3],first[3],self.point))
        radius=hypot(*delta)
        if not isfinite(radius):raise ValueError('group spring distance is not representable')
        extension=_sum((radius,-self.rest_length));energy=_product(.5,self.stiffness,extension,extension)
        return first,second,delta,radius,extension,energy,True

    def response(self,state):
        first,second,delta,radius,extension,energy,active=self._measure(state);sign=-1. if second is None else 1.;force=tuple(_ratio((sign,self.stiffness,extension,v),(radius,)) for v in delta) if radius and active else (0.,)*3;magnitude=hypot(*force)
        if not isfinite(magnitude):raise ValueError('group spring total force is not representable')
        return GroupSpringResponse(energy,radius,extension,force,copysign(magnitude,extension))

    def _evaluate(self,state,tally):
        first,second,delta,radius,extension,energy,active=self._measure(state);forces=[(0.,)*3]*len(state.ids);lower=None
        if radius and active and self.stiffness:
            groups=((first,-1.),) if second is None else ((first,1.),(second,-1.))
            for frame,sign in groups:
                indices,masses,anchor,offset,denominator=frame
                for i,mass in zip(indices,masses):forces[i]=tuple(_sum((before,_ratio((sign,self.stiffness,extension,mass,v),(*denominator,radius)))) for before,v in zip(forces[i],delta))
            if tally is not None and self.virial_mode=='position':
                lever=tuple(_sum((a,b)) for a,b in zip(first[2],first[3])) if second is None else tuple(_sum((a,-b,c,-d)) for a,b,c,d in zip(second[2],first[2],second[3],first[3]));components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));values=tuple(_ratio((-self.stiffness,extension,lever[a],delta[b]),(radius,)) for a,b in components)
                for k,value in enumerate(values[:6]):tally[k]+=value
                lower=values[6:]
        return Evaluation(energy,tuple(forces),virial_lower=lower)

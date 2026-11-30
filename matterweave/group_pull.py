"""Constant-magnitude pulling of unwrapped group mass centers."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import hypot,isfinite

from .core import Evaluation
from .group_spring import _frame
from .gyration_spring import _particles
from .interactions import _number
from .mass_means import _ratio
from .mass_rotation import _product,_sum
from .potentials import _VirialPotential
from .structure import _positive_integer


@dataclass(frozen=True)
class GroupPullResponse:
    """Potential, projected separation and total force on the first group."""
    energy: float
    distance: float
    force: tuple


@dataclass(frozen=True)
class GroupPull(_VirialPotential):
    """Conservative constant-force tether or two-group pull.

    Positive force attracts a mass center toward point or toward the
    second group. A coupled direction fixes the line of force in space;
    otherwise the direction follows the current projected separation.
    Empty groups and coincident radial centers have zero force.
    """
    force: float
    point: tuple = (0.,0.,0.)
    particles: tuple = None
    second_particles: tuple = None
    axes: str = 'xyz'
    direction: tuple = None
    virial_mode: str = 'none'
    max_atoms: int = 1000000

    def __post_init__(self):
        _number(self.force,'group pull force');limit=_positive_integer(self.max_atoms,'max_atoms')
        if not isinstance(self.axes,str) or any(k not in 'xyz' for k in self.axes) or len(set(self.axes))!=len(self.axes):raise ValueError('group pull axes require distinct x, y or z components')
        if self.virial_mode not in ('none','position'):raise ValueError('group pull virial_mode must be none or position')
        def row(values,name):
            try:values=tuple(islice(iter(values),4))
            except TypeError as exc:raise ValueError('group pull '+name+' requires three finite numbers') from exc
            if len(values)!=3:raise ValueError('group pull '+name+' requires three finite numbers')
            for value in values:_number(value,'group pull '+name)
            return tuple(map(float,values))
        point=row(self.point,'point');direction=None if self.direction is None else row(self.direction,'direction')
        if direction is not None:
            if self.second_particles is None:raise ValueError('group pull fixed direction requires a second group')
            if not any(v for k,v in zip('xyz',direction) if k in self.axes):raise ValueError('group pull direction must have an active nonzero component')
        object.__setattr__(self,'force',float(self.force));object.__setattr__(self,'point',point);object.__setattr__(self,'direction',direction);object.__setattr__(self,'axes',''.join(k for k in 'xyz' if k in self.axes));object.__setattr__(self,'max_atoms',limit)
        for name in ('particles','second_particles'):object.__setattr__(self,name,_particles(getattr(self,name),limit))
        if self.second_particles is not None and any(point):raise ValueError('group pull point must be zero for a coupled pull')

    def _measure(self,state):
        first=_frame(state,self.particles,self.max_atoms);second=_frame(state,self.second_particles,self.max_atoms) if self.second_particles is not None else None
        if not first[0] or (second is not None and not second[0]):return first,second,(0.,)*3,0.,(0.,)*3,(),0.
        if second is None:lever=tuple(_sum((a,b)) for a,b in zip(first[2],first[3]));delta=tuple(_sum((a,b,-p)) if k in self.axes else 0. for k,a,b,p in zip('xyz',first[2],first[3],self.point))
        else:lever=tuple(_sum((a,-b,c,-d)) for a,b,c,d in zip(second[2],first[2],second[3],first[3]));delta=tuple(v if k in self.axes else 0. for k,v in zip('xyz',lever))
        radius=hypot(*delta)
        if not isfinite(radius):raise ValueError('group pull distance is not representable')
        direction=delta if self.direction is None else tuple(v if k in self.axes else 0. for k,v in zip('xyz',self.direction));scale=max(map(abs,direction))
        if not scale:return first,second,lever,radius,direction,(),0.
        norm=hypot(*(v/scale for v in direction));denominator=(scale,norm)
        if self.direction is None:energy=_product(self.force,radius)
        else:
            value=Fraction(self.force)*sum((Fraction(a)*Fraction(b) for a,b in zip(delta,direction)),Fraction(0))/Fraction(scale)/Fraction(norm)
            try:energy=float(value)
            except OverflowError as exc:raise ValueError('group pull energy is not representable') from exc
        return first,second,lever,radius,direction,denominator,energy

    def response(self,state):
        first,second,lever,radius,direction,denominator,energy=self._measure(state);sign=-1. if second is None else 1.;force=tuple(_ratio((sign,self.force,v),denominator) for v in direction) if denominator else (0.,)*3
        return GroupPullResponse(energy,radius,force)

    def _evaluate(self,state,tally):
        first,second,lever,radius,direction,denominator,energy=self._measure(state);forces=[(0.,)*3 for _ in state.ids];lower=None
        if denominator and self.force:
            groups=((first,-1.),) if second is None else ((first,1.),(second,-1.))
            for frame,sign in groups:
                indices,masses,anchor,offset,total=frame
                for i,mass in zip(indices,masses):forces[i]=tuple(_sum((before,_ratio((sign,self.force,mass,v),(*total,*denominator)))) for before,v in zip(forces[i],direction))
            if tally is not None and self.virial_mode=='position':
                components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));values=tuple(_ratio((-self.force,lever[a],direction[b]),denominator) for a,b in components)
                for k,value in enumerate(values[:6]):tally[k]+=value
                lower=values[6:]
        return Evaluation(energy,tuple(forces),virial_lower=lower)

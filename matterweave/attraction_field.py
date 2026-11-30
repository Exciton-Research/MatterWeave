"""Constant-magnitude attraction to fixed points, lines or planes."""

from dataclasses import dataclass
from itertools import islice
from math import hypot,isfinite,remainder

from .core import Evaluation
from .gyration_spring import _particles
from .interactions import _number
from .mass_means import _ratio
from .mass_rotation import _product,_sum
from .potentials import _VirialPotential
from .structure import _positive_integer


@dataclass(frozen=True)
class AttractionField(_VirialPotential):
    """U=magnitude*max(distance-dead_zone,0) for each selected center.

    None target components exclude coordinates. Nearest periodic images
    are supported for full points in any Cell, and projected targets in
    orthogonal cells. images='none' uses unwrapped world coordinates and
    supports every target projection in tilted cells too.
    """
    magnitude: float
    point: tuple = (0.,0.,0.)
    dead_zone: float = 0.
    particles: tuple = None
    images: str = 'nearest'
    virial_mode: str = 'none'
    max_atoms: int = 1000000

    def __post_init__(self):
        _number(self.magnitude,'attraction force magnitude');_number(self.dead_zone,'attraction dead zone',nonnegative=True);limit=_positive_integer(self.max_atoms,'max_atoms')
        try:point=tuple(islice(iter(self.point),4))
        except TypeError as exc:raise ValueError('attraction point requires three numbers or None') from exc
        if len(point)!=3:raise ValueError('attraction point requires three numbers or None')
        for value in point:
            if value is not None:_number(value,'attraction target coordinate')
        if self.images not in ('nearest','none'):raise ValueError('attraction images must be nearest or none')
        if self.virial_mode not in ('none','position'):raise ValueError('attraction virial_mode must be none or position')
        object.__setattr__(self,'magnitude',float(self.magnitude));object.__setattr__(self,'dead_zone',float(self.dead_zone));object.__setattr__(self,'point',tuple(None if v is None else float(v) for v in point));object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'particles',_particles(self.particles,limit))

    def _evaluate(self,state,tally):
        selected=set(state.ids if self.particles is None else self.particles)
        if len(selected)>self.max_atoms:raise ValueError('attraction group exceeds max_atoms')
        if not selected.issubset(state.ids):raise ValueError('attraction group contains missing particle IDs')
        forces=[(0.,)*3]*len(state.ids);energies=[];components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));moments=[[] for pair in components] if tally is not None and self.virial_mode=='position' else None;periodic=self.images=='nearest' and state.cell is not None and any(state.cell.periodic)
        if selected and self.magnitude and any(v is not None for v in self.point):
            if periodic and any(state.cell.tilts) and any(v is None for v in self.point):raise ValueError('projected attraction in a tilted periodic cell requires images=none')
            for i in sorted((i for i,pid in enumerate(state.ids) if pid in selected),key=lambda i:state.ids[i]):
                position=state.positions[i];delta=tuple(_sum((v,-p)) if p is not None else 0. for v,p in zip(position,self.point))
                if periodic:delta=state.cell.minimum_image(delta) if any(state.cell.tilts) else tuple(remainder(v,length) if active else v for v,length,active in zip(delta,state.cell.lengths,state.cell.periodic))
                radius=hypot(*delta)
                if not isfinite(radius):raise ValueError('attraction distance is not representable')
                if radius<=self.dead_zone:continue
                energies.append(_product(self.magnitude,radius-self.dead_zone));forces[i]=tuple(_ratio((-self.magnitude,v),(radius,)) for v in delta)
                if moments is not None:
                    lever=tuple(_sum((p,d)) if p is not None else v for p,d,v in zip(self.point,delta,position)) if periodic else position
                    for values,(a,b) in zip(moments,components):values.append(_product(lever[a],forces[i][b]))
        lower=None
        if moments is not None:
            values=tuple(_sum(row) for row in moments)
            for k,value in enumerate(values[:6]):tally[k]+=value
            lower=values[6:]
        return Evaluation(_sum(energies),tuple(forces),virial_lower=lower)

    def total_force(self,state):
        result=self.evaluate(state)
        return tuple(_sum(row[k] for row in result.forces) for k in range(3))

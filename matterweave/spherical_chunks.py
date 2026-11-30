"""Concentric spherical shell labels with stable distances and explicit images."""

from dataclasses import dataclass
from math import floor,hypot,isfinite
from numbers import Integral

from .interactions import _number
from .region_kinetics import region_particle_ids
from .spatial_chunks import _bounded
from .structure import _group,_positive_integer
from .velocity_initialization import _position


@dataclass(frozen=True)
class SphericalChunks:
    ids: tuple
    assignments: tuple
    original_labels: tuple
    coordinates: tuple
    counts: tuple
    center: tuple
    radial_edges: tuple
    periodic: bool
    dimension: int

    @property
    def labels(self):return tuple(range(1,len(self.original_labels)+1))


def spherical_chunks(state,center,radii,bins,*,units='box',lattice=None,
                       periodic=False,dimension=3,discard='mixed',compress=False,
                       ids=None,region=None,step=None,max_atoms=1000000,max_chunks=100000):
    """Assign primary coordinates to equal-width radial shells.

    Radii and returned coordinates are physical spherical distances,
    including in tilted cells. Reduced radii scale with cell length x;
    lattice radii scale with lattice spacing x. periodic=True uses the
    closest image of the actual cell, rather than independent Cartesian
    wrapping in a tilted domain. No shell volume must be representable.
    """
    limit=_positive_integer(max_atoms,'max_atoms');chunk_limit=_positive_integer(max_chunks,'max_chunks');count=_positive_integer(bins,'bins')
    if count>chunk_limit:raise ValueError('spherical bin count exceeds max_chunks')
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('spherical dimension must be two or three')
    if type(periodic) is not bool or type(compress) is not bool or discard not in ('yes','no','mixed'):raise ValueError('invalid spherical periodic, compression or discard setting')
    if units not in ('box','lattice','reduced'):raise ValueError('spherical units must be box, lattice or reduced')
    point=_bounded(center,3,'spherical center requires three finite components');ends=_bounded(radii,2,'spherical radii require two increasing nonnegative values')
    if len(point)!=3 or len(ends)!=2:raise ValueError('spherical center and radii have invalid shape')
    for value in point:_number(value,'spherical center')
    for value in ends:_number(value,'spherical radius',nonnegative=True)
    if ends[1]<=ends[0]:raise ValueError('spherical radii must be increasing')
    point=tuple(map(float,point));lower,upper=map(float,ends)
    if units=='reduced':
        if state.cell is None:raise ValueError('reduced spherical bins require a cell')
        point=state.cell.cartesian(point);lower*=state.cell.lengths[0];upper*=state.cell.lengths[0]
    elif units=='lattice':
        spacing=_bounded(lattice,3,'spherical lattice requires three positive spacings')
        if len(spacing)!=3:raise ValueError('spherical lattice requires three positive spacings')
        for value in spacing:_number(value,'lattice spacing',positive=True)
        spacing=tuple(map(float,spacing));point=tuple(v*a for v,a in zip(point,spacing));lower*=spacing[0];upper*=spacing[0]
    if units!='lattice' and lattice is not None:raise ValueError('spherical lattice spacings require lattice units')
    if not all(isfinite(v) for v in (*point,lower,upper)) or upper<=lower:raise ValueError('scaled spherical geometry is not representable')
    if dimension==2 and point[2]!=0.:raise ValueError('two-dimensional spherical centers must have zero z')
    if dimension==2 and state.cell is not None and any(state.cell.tilts[1:]):raise ValueError('two-dimensional spherical cells require zero xz and yz tilts')
    if periodic:
        if state.cell is None:raise ValueError('periodic spherical bins require a cell')
        if any(p and upper>length*.5 for p,length in zip(state.cell.periodic[:dimension],state.cell.lengths[:dimension])):raise ValueError('spherical radius exceeds a periodic half-box length')
    span=upper-lower;edges=tuple(lower+span*(i/count) for i in range(count))+(upper,)
    if any(b<=a for a,b in zip(edges,edges[1:])):raise ValueError('spherical bin edges are not distinct at this scale')
    selected=_group(state,ids) if region is None else frozenset(region_particle_ids(state,region,ids=ids,step=step,max_atoms=limit))
    if len(selected)>limit:raise ValueError('spherical chunk group exceeds max_atoms')
    assigned=[]
    for i,pid in enumerate(state.ids):
        if pid not in selected:assigned.append(0);continue
        position=_position(state,i,True)
        if dimension==2 and position[2]!=0.:raise ValueError('two-dimensional spherical owners must have zero z')
        delta=tuple(v-c for v,c in zip(position,point))
        if not all(map(isfinite,delta)):raise ValueError('spherical relative position is not representable')
        if periodic:delta=state.cell.minimum_image(delta)
        radius=hypot(*delta)
        if not isfinite(radius):raise ValueError('spherical distance is not representable')
        if radius<lower:label=0 if discard=='yes' else 1
        elif radius>=upper:label=0 if discard=='yes' else count
        else:label=min(count,1+floor(((radius-lower)/span)*count))
        assigned.append(label)
    originals=tuple(sorted(set(assigned)-{0})) if compress else tuple(range(1,count+1));lookup={label:i+1 for i,label in enumerate(originals)};assignments=tuple(lookup.get(label,0) for label in assigned);population=[0]*len(originals)
    for label in assignments:
        if label:population[label-1]+=1
    coordinates=tuple((edges[label-1]*.5+edges[label]*.5,) for label in originals);chosen=tuple(pid for pid,label in zip(state.ids,assignments) if label)
    return SphericalChunks(chosen,assignments,originals,coordinates,tuple(population),point,edges,periodic,int(dimension))

"""Current-cell slabs, pencils and bricks with source chunk numbering."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import floor,isfinite

from .interactions import _number
from .region_kinetics import region_particle_ids
from .structure import _group,_positive_integer
from .velocity_initialization import _position


def _bounded(values,limit,message):
    result=[]
    try:
        for value in values:
            if len(result)>=limit:raise ValueError(message)
            result.append(value)
    except TypeError as exc:raise ValueError(message) from exc
    return tuple(result)


@dataclass(frozen=True)
class SpatialChunks:
    ids: tuple
    assignments: tuple
    original_labels: tuple
    coordinates: tuple
    counts: tuple
    dimensions: tuple
    bin_counts: tuple
    offsets: tuple
    widths: tuple
    units: str

    @property
    def labels(self):return tuple(range(1,len(self.original_labels)+1))


def _extent(lower,upper,origin,width,limit):
    inverse=1./width
    if not isfinite(inverse):raise ValueError('spatial bin inverse width is not representable')
    ratios=((lower-origin)*inverse,(upper-origin)*inverse)
    if not all(map(isfinite,ratios)):raise ValueError('spatial bin extent is not representable')
    if origin<lower:lo=origin+int(ratios[0])*width
    else:
        lo=origin-int(-ratios[0])*width
        if lo>lower:lo-=width
    if origin<upper:
        hi=origin+int(ratios[1])*width
        if hi<upper:hi+=width
    else:hi=origin-int(-ratios[1])*width
    span=(hi-lo)*inverse
    if not isfinite(span) or span>limit:raise ValueError('spatial bin count exceeds max_chunks')
    count=floor(span+.5)
    if count<=0:raise ValueError('spatial bin extent must contain at least one bin')
    return lo,count,inverse


def spatial_chunks(state,dimensions,*,units='reduced',lattice=None,bounds=None,
                     discard='mixed',compress=False,ids=None,region=None,step=None,
                     max_atoms=1000000,max_chunks=100000):
    """Assign current coordinates to one, two or three configured bin axes.

    dimensions contains (axis,origin,width) triples, with distinct x/y/z
    axes and lower/center/upper or numeric origins. The last configured
    axis varies fastest. Numeric bounds and lattice spacings are explicit.
    Positive labels feed chunk analysis functions; zero excludes an owner.
    """
    if state.cell is None:raise ValueError('spatial chunks require a cell')
    if units not in ('box','lattice','reduced'):raise ValueError('spatial units must be box, lattice or reduced')
    if any(state.cell.tilts) and units!='reduced':raise ValueError('tilted spatial chunks require reduced units')
    if discard not in ('yes','no','mixed') or type(compress) is not bool:raise ValueError('invalid spatial discard or compression setting')
    limit=_positive_integer(max_atoms,'max_atoms');chunk_limit=_positive_integer(max_chunks,'max_chunks');rows=_bounded(dimensions,3,'spatial chunks require one to three axis triples')
    if not rows:raise ValueError('spatial chunks require one to three axis triples')
    if units=='lattice':
        spacing=_bounded(lattice,3,'lattice requires three positive spacings')
        if len(spacing)!=3:raise ValueError('lattice requires three positive spacings')
        for value in spacing:_number(value,'lattice spacing',positive=True)
        spacing=tuple(map(float,spacing))
    else:
        if lattice is not None:raise ValueError('lattice spacings require lattice units')
        spacing=(1.,)*3
    bounds={} if bounds is None else bounds
    if not isinstance(bounds,Mapping) or set(bounds)-set('xyz'):raise ValueError('spatial bounds require an axis mapping')
    specs=[];axes=[];counts=[];offsets=[];widths=[];inverses=[];clamps=[];total=1
    for data in rows:
        row=_bounded(data,3,'spatial axis requires axis, origin and width')
        if len(row)!=3 or row[0] not in ('x','y','z') or row[0] in axes:raise ValueError('spatial axes must be distinct x, y or z triples')
        axis,origin,width=row;index='xyz'.index(axis);_number(width,'spatial bin width',positive=True);width=float(width)*spacing[index];extent=1. if units=='reduced' else state.cell.lengths[index]
        if not isfinite(width) or not width:raise ValueError('scaled spatial width is not representable')
        ends=_bounded(bounds.get(axis,('lower','upper')),2,'spatial bounds require lower and upper values')
        if len(ends)!=2:raise ValueError('spatial bounds require lower and upper values')
        numeric=[];values=[]
        for value,symbol,default in zip(ends,('lower','upper'),(0.,extent)):
            boundary=value is None or value==symbol;numeric.append(not boundary)
            if boundary:values.append(default)
            else:_number(value,'spatial bound');values.append(float(value)*spacing[index])
        low,high=values
        if not all(map(isfinite,values)) or high<=low:raise ValueError('spatial bounds must be finite and increasing')
        if isinstance(origin,str):
            if origin not in ('lower','center','upper'):raise ValueError('invalid spatial bin origin')
            anchor=low if origin=='lower' else high if origin=='upper' else low*.5+high*.5
        else:_number(origin,'spatial bin origin');anchor=float(origin)*spacing[index]
        if not isfinite(anchor):raise ValueError('spatial bin origin is not representable')
        offset,count,inverse=_extent(low,high,anchor,width,chunk_limit);total*=count
        if total>chunk_limit:raise ValueError('spatial bin count exceeds max_chunks')
        specs.append((axis,origin if isinstance(origin,str) else float(origin),float(row[2])));axes.append(axis);counts.append(count);offsets.append(offset);widths.append(width);inverses.append(inverse);clamps.append(tuple(discard=='no' or discard=='mixed' and not flag for flag in numeric))
    if set(bounds)-set(axes):raise ValueError('spatial bounds require a configured axis')
    selected=_group(state,ids) if region is None else frozenset(region_particle_ids(state,region,ids=ids,step=step,max_atoms=limit))
    if len(selected)>limit:raise ValueError('spatial chunk group exceeds max_atoms')
    assigned=[]
    for i,pid in enumerate(state.ids):
        if pid not in selected:assigned.append(0);continue
        position=state.cell.fractional(state.positions[i]) if units=='reduced' else _position(state,i,True)
        if not all(map(isfinite,position)):raise ValueError('spatial particle coordinates are not representable')
        if units=='reduced':position=tuple(v-floor(v) if periodic else v for v,periodic in zip(position,state.cell.periodic))
        label=0
        for axis,count,offset,inverse,clamp in zip(axes,counts,offsets,inverses,clamps):
            value=(position['xyz'.index(axis)]-offset)*inverse
            if not isfinite(value):raise ValueError('spatial bin index is not representable')
            index=floor(value)
            if index<0:
                if not clamp[0]:label=-1;break
                index=0
            elif index>=count:
                if not clamp[1]:label=-1;break
                index=count-1
            label=label*count+index
        assigned.append(label+1)
    originals=tuple(sorted(set(assigned)-{0})) if compress else tuple(range(1,total+1));lookup={label:i+1 for i,label in enumerate(originals)};assignments=tuple(lookup.get(label,0) for label in assigned);population=[0]*len(originals);coordinates=[]
    for label in assignments:
        if label:population[label-1]+=1
    for label in originals:
        index=label-1;coordinate=[]
        for count,offset,width in reversed(tuple(zip(counts,offsets,widths))):
            index,part=divmod(index,count);coordinate.append(offset+(part+.5)*width)
        if not all(map(isfinite,coordinate)):raise ValueError('spatial bin coordinates are not representable')
        coordinates.append(tuple(reversed(coordinate)))
    chosen=tuple(pid for pid,label in zip(state.ids,assignments) if label)
    return SpatialChunks(chosen,assignments,originals,tuple(coordinates),tuple(population),tuple(specs),tuple(counts),tuple(offsets),tuple(widths),'reduced' if units=='reduced' else 'box')

"""World-axis cylindrical shells combined with current-cell axial slabs."""

from collections.abc import Mapping
from dataclasses import dataclass,replace
from math import floor,hypot,isfinite,remainder
from numbers import Integral

from .interactions import _number
from .region_kinetics import region_particle_ids
from .spatial_chunks import _bounded,spatial_chunks
from .structure import _group,_positive_integer
from .velocity_initialization import _position


@dataclass(frozen=True)
class CylindricalChunks:
    ids: tuple
    assignments: tuple
    original_labels: tuple
    coordinates: tuple
    counts: tuple
    axis: str
    center: tuple
    radial_edges: tuple
    axial_count: int
    axial_offset: float
    axial_width: float
    axial_units: str
    radial_images: str
    dimension: int

    @property
    def labels(self):return tuple(range(1,len(self.original_labels)+1))


def cylindrical_chunks(state,axial,center,radii,bins,*,units='reduced',lattice=None,
                         bounds=None,radial_images='none',dimension=3,discard='mixed',
                         compress=False,ids=None,region=None,step=None,
                         max_atoms=1000000,max_chunks=100000):
    """Combine radial shells with slabs from one (axis,origin,width) triple.

    Axial labels vary fastest. Center supplies the two perpendicular
    coordinates in ascending x/y/z order. Radial distances are physical
    circles about the world axis; axial slabs follow current cell faces.
    radial_images='cartesian' explicitly applies the source convention of
    independent Cartesian periodic distances in perpendicular dimensions.
    """
    if state.cell is None:raise ValueError('cylindrical chunks require a cell')
    count=_positive_integer(bins,'bins');limit=_positive_integer(max_atoms,'max_atoms');chunk_limit=_positive_integer(max_chunks,'max_chunks')
    if count>chunk_limit:raise ValueError('cylindrical bin count exceeds max_chunks')
    row=_bounded(axial,3,'cylindrical axial bins require axis, origin and width')
    if len(row)!=3 or row[0] not in ('x','y','z'):raise ValueError('cylindrical axial bins require x, y or z')
    axis='xyz'.index(row[0]);perpendicular=tuple(k for k in range(3) if k!=axis)
    if radial_images not in ('none','cartesian'):raise ValueError('radial_images must be none or cartesian')
    if type(compress) is not bool or discard not in ('yes','no','mixed'):raise ValueError('invalid cylindrical compression or discard setting')
    if bounds is not None and not isinstance(bounds,Mapping):raise ValueError('cylindrical bounds require an axis mapping')
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('cylindrical dimension must be two or three')
    if dimension==2 and (axis!=2 or any(state.cell.tilts[1:])):raise ValueError('two-dimensional cylindrical bins require z axis and zero xz/yz tilts')
    values=_bounded(center,2,'cylindrical center requires two finite components');ends=_bounded(radii,2,'cylindrical radii require two increasing nonnegative values')
    if len(values)!=2 or len(ends)!=2:raise ValueError('cylindrical center and radii have invalid shape')
    for value in values:_number(value,'cylindrical center')
    for value in ends:_number(value,'cylindrical radius',nonnegative=True)
    lower,upper=map(float,ends)
    if upper<=lower:raise ValueError('cylindrical radii must be increasing')
    point=[0.,0.,0.]
    for k,value in zip(perpendicular,values):point[k]=float(value)
    if units=='reduced':point=state.cell.cartesian(point);scale=state.cell.lengths[perpendicular[0]]
    elif units=='lattice':
        spacing=_bounded(lattice,3,'cylindrical lattice requires three positive spacings')
        if len(spacing)!=3:raise ValueError('cylindrical lattice requires three positive spacings')
        for value in spacing:_number(value,'lattice spacing',positive=True)
        spacing=tuple(map(float,spacing));point=tuple(v*a for v,a in zip(point,spacing));scale=spacing[perpendicular[0]]
    elif units=='box':point=tuple(point);scale=1.
    else:raise ValueError('cylindrical units must be box, lattice or reduced')
    lower*=scale;upper*=scale
    if not all(isfinite(v) for v in (*point,lower,upper)) or upper<=lower:raise ValueError('scaled cylindrical geometry is not representable')
    if radial_images=='cartesian' and any(state.cell.periodic[k] and upper>state.cell.lengths[k]*.5 for k in perpendicular):raise ValueError('cylindrical radius exceeds a periodic perpendicular half-box length')
    span=upper-lower;edges=tuple(lower+span*(i/count) for i in range(count))+(upper,)
    if any(b<=a for a,b in zip(edges,edges[1:])):raise ValueError('cylindrical bin edges are not distinct at this scale')
    selected=_group(state,ids) if region is None else frozenset(region_particle_ids(state,region,ids=ids,step=step,max_atoms=limit))
    if len(selected)>limit:raise ValueError('cylindrical group exceeds max_atoms')
    view=state;axial_bounds=bounds
    if dimension==2:
        if any(state.positions[i][2]!=0. for i,pid in enumerate(state.ids) if pid in selected):raise ValueError('two-dimensional cylindrical owners must have zero z')
        if units=='reduced':view=replace(state,positions=tuple((x,y,state.cell.lengths[2]*.5) for x,y,z in state.positions))
        else:
            axial_bounds={} if bounds is None else dict(bounds)
            if 'z' not in axial_bounds:
                height=state.cell.lengths[2]/(spacing[2] if units=='lattice' else 1.);axial_bounds['z']=(-height*.5,height*.5)
    slabs=spatial_chunks(view,(row,),units=units,lattice=lattice,bounds=axial_bounds,discard=discard,ids=tuple(pid for pid in state.ids if pid in selected),max_atoms=limit,max_chunks=chunk_limit//count);nslab=slabs.bin_counts[0];assigned=[]
    for i,slab in enumerate(slabs.assignments):
        if not slab:assigned.append(0);continue
        position=_position(state,i,True);delta=[]
        for k in perpendicular:
            value=position[k]-point[k]
            if not isfinite(value):raise ValueError('cylindrical relative position is not representable')
            if radial_images=='cartesian' and state.cell.periodic[k]:
                value=remainder(value,state.cell.lengths[k])
            delta.append(value)
        radius=hypot(*delta)
        if not isfinite(radius):raise ValueError('cylindrical radius is not representable')
        if radius<lower:radial=0 if discard=='yes' else 1
        elif radius>=upper:radial=0 if discard=='yes' else count
        else:radial=min(count,1+floor(((radius-lower)/span)*count))
        assigned.append((radial-1)*nslab+slab if radial else 0)
    originals=tuple(sorted(set(assigned)-{0})) if compress else tuple(range(1,count*nslab+1));lookup={label:i+1 for i,label in enumerate(originals)};assignments=tuple(lookup.get(label,0) for label in assigned);population=[0]*len(originals);coordinates=[]
    for label in assignments:
        if label:population[label-1]+=1
    for label in originals:
        radial,slab=divmod(label-1,nslab);coordinates.append((edges[radial]*.5+edges[radial+1]*.5,slabs.offsets[0]+(slab+.5)*slabs.widths[0]))
    chosen=tuple(pid for pid,label in zip(state.ids,assignments) if label)
    return CylindricalChunks(chosen,assignments,originals,tuple(coordinates),tuple(population),row[0],tuple(point),edges,nslab,slabs.offsets[0],slabs.widths[0],slabs.units,radial_images,int(dimension))

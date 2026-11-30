"""Snapshot coordinate displacements and finite-body configuration rotations."""

from dataclasses import replace
from math import cos,fsum,hypot,isfinite,sin
from numbers import Integral

from .core import vector
from .force_moments import _rows
from .interactions import _number
from .rotation import multiply
from .structure import _group,_positive_integer
from .velocity_bias import _axis,ramp_velocity_bias
from .velocity_initialization import _ParkMiller,_geometry_seed,_position,_seed


def _selection(state,ids,dimension,max_atoms):
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('displacement dimension must be two or three')
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
    if len(indices)>limit:raise ValueError('displacement group exceeds max_atoms')
    return indices


def _lattice(lattice):
    if lattice is None:return (1.,)*3
    values=tuple(vector(lattice))
    for value in values:_number(value,'displacement lattice spacing',positive=True)
    return tuple(map(float,values))


def _scaled(values,scales,name):
    values=tuple(vector(values))
    for value in values:_number(value,name)
    result=tuple(float(v)*scale for v,scale in zip(values,scales))
    if not all(map(isfinite,result)):raise ValueError('scaled '+name+' is not representable')
    return result


def _apply(state,offsets,indices,dimension):
    if not indices:return state
    positions=list(state.positions)
    for i in indices:
        try:row=tuple(fsum((value,delta)) if delta and k<dimension else value for k,(value,delta) in enumerate(zip(positions[i],offsets[i])))
        except OverflowError as exc:raise ValueError('displaced position is not representable') from exc
        if not all(map(isfinite,row)):raise ValueError('displaced position is not finite')
        positions[i]=row
    return replace(state,positions=tuple(positions))


def displace_particles(state,displacements,*,ids=None,lattice=None,dimension=3,max_atoms=1000000):
    """Apply one supplied displacement vector per primary owner to selected IDs."""
    indices=_selection(state,ids,dimension,max_atoms);scales=_lattice(lattice);rows=_rows(displacements,len(state.ids),'particle displacement');rows=tuple(_scaled(tuple(v if k<dimension else 0. for k,v in enumerate(row)),scales,'particle displacement') for row in rows)
    return _apply(state,rows,indices,dimension)


def translate_particles(state,displacement,*,ids=None,lattice=None,dimension=3,max_atoms=1000000):
    """Translate selected unwrapped coordinates; velocities and spin are fixed."""
    indices=_selection(state,ids,dimension,max_atoms);scales=_lattice(lattice);values=tuple(vector(displacement))
    for value in values:_number(value,'translation displacement')
    delta=_scaled(tuple(v if k<dimension else 0. for k,v in enumerate(values)),scales,'translation displacement')
    return _apply(state,(delta,)*len(state.ids),indices,dimension)


def displace_ramp(state,displacement_axis,bounds,coordinate_axis,coordinate_bounds,*,ids=None,
                  lattice=None,wrapped=True,dimension=3,max_atoms=1000000):
    """Displace along a clamped position-dependent ramp in one Cartesian axis."""
    indices=_selection(state,ids,dimension,max_atoms);axis=_axis(displacement_axis,'displacement axis')
    if dimension==2 and axis==2:raise ValueError('two-dimensional ramps cannot displace z')
    rows=ramp_velocity_bias(state,axis,bounds,coordinate_axis,coordinate_bounds,ids=tuple(state.ids[i] for i in indices),lattice=lattice,wrapped=wrapped,max_atoms=max_atoms)
    return _apply(state,rows,indices,dimension)


def displace_random(state,amplitudes,seed,*,ids=None,lattice=None,wrapped=True,dimension=3,
                    max_atoms=1000000,max_draws=10000000):
    """Uniform coordinate-hashed random displacements sampled for each owner.

    Source signed-byte geometry seeds and five warmup draws are used.
    Positive or negative amplitudes are allowed. Two-dimensional calls
    require zero z amplitude and consume only two displacement samples.
    """
    indices=_selection(state,ids,dimension,max_atoms);amplitudes=_scaled(amplitudes,_lattice(lattice),'random displacement amplitude');seed=_seed(seed,True);limit=_positive_integer(max_draws,'max_draws')
    if type(wrapped) is not bool:raise ValueError('wrapped must be a boolean')
    if dimension==2 and amplitudes[2]:raise ValueError('two-dimensional random displacements require zero z amplitude')
    budget=[limit];rows=[(0.,)*3 for pid in state.ids]
    for i in indices:
        rng=_ParkMiller(_geometry_seed(seed,_position(state,i,wrapped)),budget)
        for k in range(5):rng.uniform()
        # Multiply by a bounded unit draw first; twice the amplitude need not fit.
        row=tuple(amplitudes[k]*(2.*(rng.uniform()-.5)) if k<dimension else 0. for k in range(3));rows[i]=row
    return _apply(state,rows,indices,dimension)


def rotate_particles(state,axis,angle,*,origin=(0.,0.,0.),ids=None,lattice=None,
                      dimension=3,max_atoms=1000000):
    """Rotate unwrapped positions and finite-body quaternions by a radian angle.

    The right-hand axis is not scaled by lattice; only origin is scaled.
    Translational velocities and world spin variables remain fixed, as in
    source configuration displacement. The cell and histories are retained.
    """
    indices=_selection(state,ids,dimension,max_atoms);origin=_scaled(origin,_lattice(lattice),'rotation origin');axis=tuple(vector(axis))
    for value in axis:_number(value,'rotation axis')
    _number(angle,'rotation angle');angle=float(angle)
    if dimension==2 and (axis[0] or axis[1]):raise ValueError('two-dimensional rotations require a z axis')
    scale=max(map(abs,axis))
    if not scale:raise ValueError('rotation axis must be nonzero')
    normalized=tuple(v/scale for v in axis);length=hypot(*normalized);unit=tuple(v/length for v in normalized)
    if not indices or not angle:return state
    cosine=cos(angle);sine=sin(angle);qrotate=(cos(.5*angle),*(v*sin(.5*angle) for v in unit));positions=list(state.positions);quaternions=list(state.quaternions) if state.quaternions is not None else None
    for i in indices:
        delta=tuple(v-c if k<dimension else 0. for k,(v,c) in enumerate(zip(positions[i],origin)))
        if not all(map(isfinite,delta)):raise ValueError('rotation lever arm is not representable')
        scale=max(map(abs,delta))
        if scale:
            direction=tuple(v/scale for v in delta);projection=fsum(v*u for v,u in zip(direction,unit));parallel=tuple(projection*u for u in unit);perpendicular=tuple(v-c for v,c in zip(direction,parallel));x,y,z=unit;px,py,pz=perpendicular;cross=(y*pz-z*py,z*px-x*pz,x*py-y*px);rotated=tuple(fsum((p,a*cosine,b*sine)) for p,a,b in zip(parallel,perpendicular,cross));row=[]
            for k,(point,value) in enumerate(zip(origin,rotated)):
                if k>=dimension:row.append(positions[i][k]);continue
                displacement=scale*value
                try:coordinate=fsum((point,displacement)) if isfinite(displacement) else scale*fsum((point/scale,value))
                except OverflowError as exc:raise ValueError('rotated position is not representable') from exc
                if not isfinite(coordinate):raise ValueError('rotated position is not finite')
                row.append(coordinate)
            positions[i]=tuple(row)
        if quaternions is not None and any(state.semiaxes[i]):quaternions[i]=multiply(qrotate,quaternions[i])
    options=dict(positions=tuple(positions))
    if quaternions is not None:options['quaternions']=tuple(quaternions)
    return replace(state,**options)

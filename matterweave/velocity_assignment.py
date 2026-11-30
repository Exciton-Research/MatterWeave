"""Immutable Cartesian velocity assignments and clamped spatial ramps."""

from dataclasses import replace
from math import fsum,isfinite
from numbers import Integral

from .interactions import _number
from .structure import _group,_positive_integer
from .velocity_bias import _axis,ramp_velocity_bias


def _selection(state,ids,dimension,max_atoms,add):
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('velocity dimension must be two or three')
    if type(add) is not bool:raise ValueError('add must be a boolean')
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
    if len(indices)>limit:raise ValueError('velocity assignment group exceeds max_atoms')
    return indices


def _row(values,dimension):
    values=tuple(values)
    if len(values)!=3:raise ValueError('velocity assignment requires three components')
    for value in values:
        if value is not None:_number(value,'assigned velocity')
    result=tuple(None if v is None else float(v) for v in values)
    if dimension==2 and result[2] not in (None,0.):raise ValueError('two-dimensional assignments require zero or unchanged z velocity')
    return result


def _apply(state,rows,indices,add):
    if not indices:return state
    velocities=list(state.velocities)
    for i in indices:
        try:row=tuple(old if value is None else fsum((old,value)) if add else value for old,value in zip(velocities[i],rows[i]))
        except OverflowError as exc:raise ValueError('assigned velocity is not representable') from exc
        if not all(map(isfinite,row)):raise ValueError('assigned velocity is not finite')
        velocities[i]=row
    return replace(state,velocities=tuple(velocities))


def assign_velocities(state,values,*,ids=None,add=False,dimension=3,max_atoms=1000000):
    """Assign physical-unit per-owner rows; None leaves a component unchanged.

    All rows are materialized from the same input snapshot. In two dimensions
    z values must be zero or None. Fields are already in physical units,
    following source velocity variables independently of lattice spacings.
    """
    indices=_selection(state,ids,dimension,max_atoms,add);rows=[]
    for row in values:
        if len(rows)>=len(state.ids):raise ValueError('velocity field requires one row per particle')
        rows.append(_row(row,dimension))
    if len(rows)!=len(state.ids):raise ValueError('velocity field requires one row per particle')
    return _apply(state,rows,indices,add)


def set_velocities(state,values,*,ids=None,add=False,lattice=None,dimension=3,max_atoms=1000000):
    """Assign constant components, optionally scaled by explicit lattice spacings."""
    indices=_selection(state,ids,dimension,max_atoms,add);row=_row(values,dimension)
    if lattice is not None:
        scales=tuple(lattice)
        if len(scales)!=3:raise ValueError('velocity lattice requires three spacings')
        for value in scales:_number(value,'velocity lattice spacing',positive=True)
        row=tuple(None if v is None else v*float(scale) for v,scale in zip(row,scales))
        if not all(v is None or isfinite(v) for v in row):raise ValueError('scaled velocity is not representable')
    return _apply(state,(row,)*len(state.ids),indices,add)


def ramp_velocities(state,velocity_axis,velocity_bounds,coordinate_axis,coordinate_bounds,
                    *,ids=None,add=False,lattice=None,wrapped=True,dimension=3,max_atoms=1000000):
    """Set or add one clamped Cartesian ramp; other components remain fixed."""
    indices=_selection(state,ids,dimension,max_atoms,add);axis=_axis(velocity_axis,'velocity axis')
    if dimension==2 and axis==2:raise ValueError('two-dimensional ramps cannot assign z velocity')
    rows=ramp_velocity_bias(state,axis,velocity_bounds,coordinate_axis,coordinate_bounds,ids=tuple(state.ids[i] for i in indices),lattice=lattice,wrapped=wrapped,max_atoms=max_atoms)
    return _apply(state,tuple(tuple(v if k==axis else None for k,v in enumerate(row)) for row in rows),indices,add)

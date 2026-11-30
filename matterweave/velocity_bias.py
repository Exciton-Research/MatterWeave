"""Explicit ramp and deforming-cell streaming velocities for snapshot analysis."""

from math import floor,fsum,isfinite
from numbers import Integral

from .core import vector
from .interactions import _number
from .structure import _group,_positive_integer


def _selection(state,ids,wrapped,max_atoms):
    if type(wrapped) is not bool:raise ValueError('wrapped must be a boolean')
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms')
    if len(selected)>limit:raise ValueError('velocity bias group exceeds max_atoms')
    return selected


def _fractional(state,index,wrapped):
    coordinates=state.cell.fractional(state.positions[index])
    if not all(map(isfinite,coordinates)):raise ValueError('velocity bias cell coordinates are not representable')
    return tuple(value-floor(value) if wrapped and periodic else value for value,periodic in zip(coordinates,state.cell.periodic))


def _axis(value,name):
    if isinstance(value,str) and value in ('x','y','z'):return 'xyz'.index(value)
    if isinstance(value,Integral) and not isinstance(value,bool) and value in (0,1,2):return int(value)
    raise ValueError(name+' must be x, y, z or an axis index')


def _bounds(values,name):
    values=tuple(values)
    if len(values)!=2:raise ValueError(name+' requires two values')
    for value in values:_number(value,name)
    return tuple(map(float,values))


def ramp_velocity_bias(state,velocity_axis,velocity_bounds,coordinate_axis,coordinate_bounds,
                       *,ids=None,wrapped=True,lattice=None,max_atoms=1000000):
    """Clamped linear streaming velocity in one Cartesian direction.

    Bounds may increase or decrease; coordinate endpoints must be distinct.
    Optional lattice spacings scale velocities by velocity_axis and spatial
    bounds by coordinate_axis, matching source units lattice. Default
    wrapped positions reproduce source's primary-box coordinate convention.
    """
    selected=_selection(state,ids,wrapped,max_atoms);a=_axis(velocity_axis,'velocity axis');b=_axis(coordinate_axis,'coordinate axis');low,high=_bounds(velocity_bounds,'ramp velocity bounds');first,last=_bounds(coordinate_bounds,'ramp coordinate bounds')
    if lattice is not None:
        lattice=tuple(map(float,vector(lattice)))
        if min(lattice)<=0:raise ValueError('ramp lattice spacings must be positive')
        low*=lattice[a];high*=lattice[a];first*=lattice[b];last*=lattice[b]
    if not all(map(isfinite,(low,high,first,last))):raise ValueError('scaled ramp bounds are not representable')
    if first==last:raise ValueError('ramp coordinate endpoints must be distinct')
    result=[]
    for i,pid in enumerate(state.ids):
        row=[0.,0.,0.]
        if pid in selected:
            position=state.cell.cartesian(_fractional(state,i,True)) if wrapped and state.cell is not None else state.positions[i];x=position[b]
            if not isfinite(x):raise ValueError('ramp position is not representable')
            if (x<=first if first<last else x>=first):fraction=0.
            elif (x>=last if first<last else x<=last):fraction=1.
            else:
                difference=last-first
                if isfinite(difference):fraction=(x-first)/difference
                else:
                    scale=max(abs(first),abs(last));fraction=(x/scale-first/scale)/(last/scale-first/scale)
            row[a]=fsum(((1-fraction)*low,fraction*high))
            if not isfinite(row[a]):raise ValueError('ramp velocity is not representable')
        result.append(tuple(row))
    return tuple(result)


def deformation_velocity_bias(state,cell_rates,*,origin_velocity=(0.,0.,0.),ids=None,
                              wrapped=True,max_atoms=1000000):
    """Hdot*lambda plus lower-origin velocity, using current cell fractions.

    Rates are lx,ly,lz,xy,xz,yz in distance/time units, independent of
    strain-rate conventions. This samples a prescribed velocity field;
    it does not deform the cell, remap velocities or install SLLOD.
    """
    selected=_selection(state,ids,wrapped,max_atoms)
    if state.cell is None:raise ValueError('deformation velocity bias requires a cell')
    rates=tuple(cell_rates)
    if len(rates)!=6:raise ValueError('deformation rates require lx,ly,lz,xy,xz,yz')
    for value in rates:_number(value,'deformation cell rate')
    xx,yy,zz,xy,xz,yz=map(float,rates);origin=tuple(map(float,vector(origin_velocity)));result=[]
    for i,pid in enumerate(state.ids):
        row=(0.,)*3
        if pid in selected:
            x,y,z=_fractional(state,i,wrapped)
            try:row=(fsum((xx*x,xy*y,xz*z,origin[0])),fsum((yy*y,yz*z,origin[1])),fsum((zz*z,origin[2])))
            except OverflowError as exc:raise ValueError('deformation streaming velocity is not representable') from exc
            if not all(map(isfinite,row)):raise ValueError('deformation streaming velocity is not finite')
        result.append(row)
    return tuple(result)

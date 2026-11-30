"""Shared validation and vector operations for fixed surfaces."""

from math import hypot

from .interactions import _number


def _vector(value,name):
    result = tuple(value)
    if len(result) != 3:
        raise ValueError(name+' needs three Cartesian components')
    for v in result:
        _number(v,name)
    return tuple(map(float,result))


def _side(side):
    if side not in ('in','out'):
        raise ValueError('region side must be in or out')


class _OutsideRegion(ValueError):
    pass


def _outside():
    raise _OutsideRegion('particle is on or outside the allowed region surface')


def _direction(delta):
    distance = hypot(*delta)
    return distance,tuple(v/distance for v in delta) if distance else None


def _bounds(values):
    bounds = tuple(values)
    if len(bounds) != 6:
        raise ValueError('block bounds need xlo,xhi,ylo,yhi,zlo,zhi')
    for v in bounds:
        _number(v,'block bound')
    if any(a >= b for a,b in zip(bounds[::2],bounds[1::2])):
        raise ValueError('block lower bounds must be below upper bounds')
    return tuple(map(float,bounds))

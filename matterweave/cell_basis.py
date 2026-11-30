"""Canonical restricted-cell coordinates for right-handed lattice vectors."""

from math import fsum,hypot,isfinite,sqrt

from .core import Cell
from .rotation import quaternion


def rotate(rotation,vector):
    return tuple(fsum(a*b for a,b in zip(row,vector)) for row in rotation)


def _cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def canonical_cell(vectors,periodic):
    """Return Cell and a proper source-to-native Cartesian rotation.

    A lies along native x; B lies in native xy with positive y; C has
    positive native z. No lattice reduction or length conversion is applied.
    """
    a,b,c = vectors
    lengths = tuple(hypot(*row) for row in vectors)
    if any(not isfinite(v) or v <= 0. for v in lengths):
        raise ValueError('general triclinic edges must have positive finite lengths')
    first = tuple(v/lengths[0] for v in a)
    normal = _cross(first,tuple(v/lengths[1] for v in b))
    norm = hypot(*normal)
    if not norm:
        raise ValueError('general triclinic edges must be independent')
    third = tuple(v/norm for v in normal)
    second = _cross(third,first)
    rotation = (first,second,third)
    bx,by,_ = rotate(rotation,b)
    cx,cy,cz = rotate(rotation,c)
    if cz <= 0.:
        raise ValueError('general triclinic cell must be independent and right-handed')
    return Cell((lengths[0],by,cz),(bx,cx,cy),periodic),rotation


def rotation_quaternion(rotation):
    """Stable unit quaternion for a proper Cartesian rotation matrix."""
    trace = sum(rotation[i][i] for i in range(3))
    if trace > 0.:
        scale = 2*sqrt(1+trace)
        values = (.25*scale,(rotation[2][1]-rotation[1][2])/scale,
                  (rotation[0][2]-rotation[2][0])/scale,(rotation[1][0]-rotation[0][1])/scale)
    else:
        i = max(range(3),key=lambda k:rotation[k][k])
        j,k = (i+1)%3,(i+2)%3
        scale = 2*sqrt(1+rotation[i][i]-rotation[j][j]-rotation[k][k])
        values = [0.]*4
        values[0] = (rotation[k][j]-rotation[j][k])/scale
        values[i+1] = .25*scale
        values[j+1] = (rotation[j][i]+rotation[i][j])/scale
        values[k+1] = (rotation[k][i]+rotation[i][k])/scale
    return quaternion(values)

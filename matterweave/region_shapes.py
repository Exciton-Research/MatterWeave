"""Cone, prism and ellipsoid surfaces with analytic closest-point forces."""

from dataclasses import dataclass,field
from itertools import product
from math import fsum,hypot,isfinite,sqrt

from .core import Cell
from .interactions import _number
from .region_geometry import _side,_vector,_outside,_direction,_bounds


def _dot(a,b):
    return fsum(x*y for x,y in zip(a,b))


def _segment(point,a,b):
    direction = tuple(y-x for x,y in zip(a,b))
    length = hypot(*direction)
    unit = tuple(v/length for v in direction)
    parameter = max(0.,min(length,_dot(tuple(x-y for x,y in zip(point,a)),unit)))
    return tuple(x+parameter*n for x,n in zip(a,unit))


@dataclass(frozen=True)
class ConeRegion:
    axis: str = 'z'
    center: tuple = (0.,0.,0.)
    radii: tuple = (1.,0.)
    lower: float = -1.
    upper: float = 1.
    side: str = 'in'

    def __post_init__(self):
        _side(self.side)
        if self.axis not in ('x','y','z'):
            raise ValueError('cone axis must be x, y or z')
        object.__setattr__(self,'center',_vector(self.center,'cone center'))
        radii = tuple(self.radii)
        if len(radii) != 2:
            raise ValueError('cone radii require lower and upper values')
        for r in radii:
            _number(r,'cone radius',nonnegative=True)
        if not any(radii):
            raise ValueError('at least one cone radius must be positive')
        object.__setattr__(self,'radii',tuple(map(float,radii)))
        for name in ('lower','upper'):
            _number(getattr(self,name),'cone '+name)
            object.__setattr__(self,name,float(getattr(self,name)))
        if self.lower >= self.upper or not isfinite(self.upper-self.lower):
            raise ValueError('cone bounds must increase within the finite range')

    def contacts(self,point,*,step=0):
        point = _vector(point,'region contact point')
        axis = 'xyz'.index(self.axis)
        rho,radial = _direction(tuple(x-c if i != axis else 0. for i,(x,c) in enumerate(zip(point,self.center))))
        z = point[axis]
        rlo,rhi = self.radii
        radius = rlo+(z-self.lower)/(self.upper-self.lower)*(rhi-rlo)
        inside = self.lower < z < self.upper and rho < radius
        if self.side == 'in' and not inside:
            _outside()
        if self.side == 'out' and self.lower <= z <= self.upper and rho <= radius:
            _outside()
        nearest = _segment((rho,z),(rlo,self.lower),(rhi,self.upper))
        candidates = [nearest,(min(rho,rlo),self.lower),(min(rho,rhi),self.upper)]
        if self.side == 'in':
            candidates = [nearest,(rho,self.lower),(rho,self.upper)]
        if self.side == 'out':
            candidates = [min(candidates,key=lambda q:hypot(rho-q[0],z-q[1]))]
        result = []
        for radius_near,z_near in candidates:
            dr,dz = rho-radius_near,z-z_near
            distance = hypot(dr,dz)
            if distance == 0.:
                _outside()
            normal = (None if radial is None and dr != 0. else
                tuple(dz/distance if i == axis else (dr*radial[i]/distance if radial is not None else 0.) for i in range(3)))
            result.append((distance,normal))
        return tuple(result)


def _least_squares(vectors,target):
    if not vectors:
        return ()
    r00 = hypot(*vectors[0])
    q0 = tuple(v/r00 for v in vectors[0])
    y0 = _dot(q0,target)
    if len(vectors) == 1:
        return (y0/r00,)
    r01 = _dot(q0,vectors[1])
    residual = tuple(v-r01*q for v,q in zip(vectors[1],q0))
    r11 = hypot(*residual)
    if not r11:
        raise ValueError('prism face directions cannot be resolved at this precision')
    q1 = tuple(v/r11 for v in residual)
    second = _dot(q1,target)/r11
    return ((y0-r01*second)/r00,second)


@dataclass(frozen=True)
class PrismRegion:
    bounds: tuple = (-1.,1.,-1.,1.,-1.,1.)
    tilts: tuple = (0.,0.,0.)
    side: str = 'in'
    _cell: object = field(init=False,repr=False,compare=False)
    _normals: tuple = field(init=False,repr=False,compare=False)
    _widths: tuple = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        _side(self.side)
        bounds = _bounds(self.bounds)
        object.__setattr__(self,'bounds',bounds)
        tilts = _vector(self.tilts,'prism tilts')
        object.__setattr__(self,'tilts',tilts)
        lengths = tuple(b-a for a,b in zip(bounds[::2],bounds[1::2]))
        if not all(map(isfinite,lengths)):
            raise ValueError('prism lengths exceed the finite range')
        cell = Cell(lengths,tilts,periodic=(False,)*3)
        columns = [cell.fractional(e) for e in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))]
        rows = tuple(zip(*columns))
        norms = tuple(hypot(*r) for r in rows)
        if any(n == 0. or not isfinite(n) for n in norms):
            raise ValueError('prism inverse lengths exceed the finite range')
        object.__setattr__(self,'_cell',cell)
        object.__setattr__(self,'_normals',tuple(tuple(v/n for v in row) for row,n in zip(rows,norms)))
        object.__setattr__(self,'_widths',tuple(1./n for n in norms))

    def contacts(self,point,*,step=0):
        point = _vector(point,'region contact point')
        delta = tuple(x-lo for x,lo in zip(point,self.bounds[::2]))
        if not all(map(isfinite,delta)):
            raise ValueError('prism coordinates exceed the finite range')
        fractional = self._cell.fractional(delta)
        if self.side == 'in':
            if not all(0. < a < 1. for a in fractional):
                _outside()
            result = []
            for a,width,normal in zip(fractional,self._widths,self._normals):
                result.extend(((a*width,normal),((1.-a)*width,tuple(-v for v in normal))))
            return tuple(result)
        if all(0. <= a <= 1. for a in fractional):
            _outside()
        vectors = self._cell.vectors
        best,best_distance = None,float('inf')
        # Enumerate bounded/free coordinates: face, edge and corner minima.
        # At most two coordinates are free on the boundary. QR avoids the
        # loss of precision caused by squaring the face condition number.
        for active in product((0.,1.,None),repeat=3):
            free = [i for i,a in enumerate(active) if a is None]
            if len(free) == 3:
                continue
            fixed = tuple(fsum(a*vectors[i][j] for i,a in enumerate(active) if a is not None) for j in range(3))
            target = tuple(a-b for a,b in zip(delta,fixed))
            weights = _least_squares([vectors[i] for i in free],target)
            if any(not 0. <= a <= 1. for a in weights):
                continue
            candidate = tuple(fixed[j]+fsum(a*vectors[i][j] for i,a in zip(free,weights)) for j in range(3))
            displacement = tuple(a-b for a,b in zip(delta,candidate))
            distance = hypot(*displacement)
            if distance < best_distance:
                best_distance,best = distance,displacement
        if not best_distance:
            _outside()
        return ((best_distance,tuple(v/best_distance for v in best)),)


@dataclass(frozen=True)
class EllipsoidRegion:
    center: tuple = (0.,0.,0.)
    semiaxes: tuple = (1.,1.,1.)
    side: str = 'in'

    def __post_init__(self):
        _side(self.side)
        object.__setattr__(self,'center',_vector(self.center,'ellipsoid center'))
        semiaxes = _vector(self.semiaxes,'ellipsoid semiaxes')
        if min(semiaxes) <= 0. or (min(semiaxes)/max(semiaxes))**2 == 0.:
            raise ValueError('ellipsoid semiaxes must be positive with resolvable squared ratios')
        object.__setattr__(self,'semiaxes',semiaxes)

    def contacts(self,point,*,step=0):
        point = _vector(point,'region contact point')
        scale = max(self.semiaxes)
        axes = tuple(a/scale for a in self.semiaxes)
        p = tuple((x-c)/scale for x,c in zip(point,self.center))
        if not all(map(isfinite,p)):
            raise ValueError('ellipsoid coordinates exceed the finite range')
        norm = hypot(*(x/a for x,a in zip(p,axes)))
        if (self.side == 'in' and norm >= 1.) or (self.side == 'out' and norm <= 1.):
            _outside()
        squared = tuple(a*a for a in axes)
        minimum = min(squared)
        gaps = tuple(a-minimum for a in squared)
        unique = True
        pole = all(x == 0. for x,gap in zip(p,gaps) if gap == 0.)
        if norm < 1. and pole:
            q = [b*x/gap if gap else 0. for b,x,gap in zip(squared,p,gaps)]
            norm_at_pole = hypot(*(x/a for x,a in zip(q,axes)))
            if norm_at_pole <= 1.:
                residual = max(0.,(1.-norm_at_pole)*(1.+norm_at_pole))
                q[gaps.index(0.)] = sqrt(minimum*residual)
                unique = residual == 0.
                delta = tuple(scale*(x-y) for x,y in zip(p,q))
                distance,normal = _direction(delta)
                return ((distance,normal if unique else None),)
        numerator = tuple(a*x for a,x in zip(axes,p))
        if any(n == 0. and x != 0. for n,x in zip(numerator,p)):
            raise ValueError('ellipsoid closest point exceeds the resolvable precision')
        def residual(t):
            values = [n/(gap+t) if gap+t else (float('inf') if n else 0.) for n,gap in zip(numerator,gaps)]
            return hypot(*values)-1.
        lo,hi = (0.,minimum) if norm < 1. else (minimum,max(minimum,hypot(*numerator)))
        # t=lambda+min(a^2) resolves the interior pole without subtracting
        # almost equal lambda and squared semiaxes. Bisection brackets the
        # unique monotone root, even for nearly axial interior points.
        for _ in range(1100):
            middle = lo+(hi-lo)/2.
            if middle == lo or middle == hi:
                break
            value = residual(middle)
            if value > 0.:
                lo = middle
            else:
                hi = middle
        else:
            raise ValueError('ellipsoid closest-point solve did not converge')
        t = lo+(hi-lo)/2.
        q = tuple(b*x/(gap+t) for b,x,gap in zip(squared,p,gaps))
        distance,normal = _direction(tuple(scale*(x-y) for x,y in zip(p,q)))
        if not distance:
            _outside()
        return ((distance,normal),)

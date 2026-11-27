"""Fixed geometric wall surfaces with analytic closest-point normals."""

from dataclasses import dataclass,field,fields
from math import fsum,hypot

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


def _outside():
    raise ValueError('particle is on or outside the allowed region surface')


def _direction(delta):
    distance = hypot(*delta)
    return distance,tuple(v/distance for v in delta) if distance else None


@dataclass(frozen=True)
class SphereRegion:
    center: tuple = (0.,0.,0.)
    radius: float = 1.
    side: str = 'in'

    def __post_init__(self):
        _side(self.side)
        object.__setattr__(self,'center',_vector(self.center,'sphere center'))
        _number(self.radius,'sphere radius',positive=True)
        object.__setattr__(self,'radius',float(self.radius))

    def contacts(self,point):
        point = _vector(point,'region contact point')
        delta = tuple(a-b for a,b in zip(point,self.center))
        rho,normal = _direction(delta)
        distance = self.radius-rho if self.side == 'in' else rho-self.radius
        if distance <= 0.:
            _outside()
        if normal is not None and self.side == 'in':
            normal = tuple(-a for a in normal)
        return ((distance,normal),)


@dataclass(frozen=True)
class PlaneRegion:
    origin: tuple = (0.,0.,0.)
    normal: tuple = (0.,0.,1.)
    side: str = 'in'
    _unit: tuple = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        _side(self.side)
        object.__setattr__(self,'origin',_vector(self.origin,'plane origin'))
        object.__setattr__(self,'normal',_vector(self.normal,'plane normal'))
        scale = max(map(abs,self.normal))
        if scale == 0.:
            raise ValueError('plane normal must be nonzero')
        scaled = tuple(v/scale for v in self.normal)
        norm = hypot(*scaled)
        object.__setattr__(self,'_unit',tuple(v/norm for v in scaled))

    def contacts(self,point):
        point = _vector(point,'region contact point')
        normal = self._unit if self.side == 'in' else tuple(-a for a in self._unit)
        distance = fsum((a-b)*n for a,b,n in zip(point,self.origin,normal))
        if distance <= 0.:
            _outside()
        return ((distance,normal),)


@dataclass(frozen=True)
class BlockRegion:
    bounds: tuple = (-1.,1.,-1.,1.,-1.,1.)
    side: str = 'in'

    def __post_init__(self):
        _side(self.side)
        bounds = tuple(self.bounds)
        if len(bounds) != 6:
            raise ValueError('block bounds need xlo,xhi,ylo,yhi,zlo,zhi')
        for v in bounds:
            _number(v,'block bound')
        if any(a >= b for a,b in zip(bounds[::2],bounds[1::2])):
            raise ValueError('block lower bounds must be below upper bounds')
        object.__setattr__(self,'bounds',tuple(map(float,bounds)))

    def contacts(self,point):
        point = _vector(point,'region contact point')
        bounds = self.bounds
        if self.side == 'in':
            result = []
            for axis,(value,lo,hi) in enumerate(zip(point,bounds[::2],bounds[1::2])):
                if not lo < value < hi:
                    _outside()
                for distance,sign in ((value-lo,1.),(hi-value,-1.)):
                    result.append((distance,tuple(sign if a == axis else 0. for a in range(3))))
            return tuple(result)
        nearest = tuple(max(lo,min(hi,a)) for a,lo,hi in zip(point,bounds[::2],bounds[1::2]))
        distance,normal = _direction(tuple(a-b for a,b in zip(point,nearest)))
        if distance == 0.:
            _outside()
        return ((distance,normal),)


@dataclass(frozen=True)
class CylinderRegion:
    axis: str = 'z'
    center: tuple = (0.,0.,0.)
    radius: float = 1.
    lower: float = None
    upper: float = None
    side: str = 'in'

    def __post_init__(self):
        _side(self.side)
        if self.axis not in ('x','y','z'):
            raise ValueError('cylinder axis must be x, y or z')
        object.__setattr__(self,'center',_vector(self.center,'cylinder center'))
        _number(self.radius,'cylinder radius',positive=True)
        object.__setattr__(self,'radius',float(self.radius))
        for name in ('lower','upper'):
            value = getattr(self,name)
            if value is not None:
                _number(value,'cylinder '+name)
                object.__setattr__(self,name,float(value))
        if self.lower is not None and self.upper is not None and self.lower >= self.upper:
            raise ValueError('cylinder lower end must be below its upper end')

    def contacts(self,point):
        point = _vector(point,'region contact point')
        axis = 'xyz'.index(self.axis)
        delta = tuple(a-b if i != axis else 0. for i,(a,b) in enumerate(zip(point,self.center)))
        rho,radial = _direction(delta)
        z = point[axis]
        if self.side == 'in':
            if rho >= self.radius or (self.lower is not None and z <= self.lower) or (self.upper is not None and z >= self.upper):
                _outside()
            result = [(self.radius-rho,tuple(-a for a in radial) if radial is not None else None)]
            for end,sign in ((self.lower,1.),(self.upper,-1.)):
                if end is not None:
                    result.append((sign*(z-end),tuple(sign if i == axis else 0. for i in range(3))))
            return tuple(result)
        radial_gap = max(0.,rho-self.radius)
        nearest_z = max(self.lower,z) if self.lower is not None else z
        nearest_z = min(self.upper,nearest_z) if self.upper is not None else nearest_z
        displacement = tuple(z-nearest_z if i == axis else (radial_gap*radial[i] if radial is not None else 0.) for i in range(3))
        distance,normal = _direction(displacement)
        if distance == 0.:
            _outside()
        return ((distance,normal),)


REGIONS = dict(sphere=SphereRegion,plane=PlaneRegion,block=BlockRegion,cylinder=CylinderRegion)


def region_spec(region):
    styles = {cls:style for style,cls in REGIONS.items()}
    if type(region) not in styles:
        raise ValueError('expected a supported fixed region')
    return dict(shape=styles[type(region)],**{f.name:getattr(region,f.name) for f in fields(region) if f.init})


def region_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('shape') not in REGIONS:
        raise ValueError('region needs shape sphere, plane, block or cylinder')
    options = dict(spec)
    shape = options.pop('shape')
    try:
        return REGIONS[shape](**options)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError('invalid '+shape+' region: '+str(exc)) from exc

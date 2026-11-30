"""Step-driven rigid translations and rotations of native region surfaces."""

from dataclasses import dataclass,field
from math import cos,fsum,hypot,isfinite,sin

from .expressions import RadialExpression
from .interactions import _number
from .region_geometry import _vector


def _cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def _multiply(matrix,vector):
    try:
        result = tuple(fsum(a*b for a,b in zip(row,vector)) for row in matrix)
    except (ArithmeticError,ValueError) as exc:
        raise ValueError('region transform exceeds the finite range') from exc
    if not all(map(isfinite,result)):
        raise ValueError('region transform exceeds the finite range')
    return result


@dataclass(frozen=True)
class MovingRegion:
    """Rotate around an origin, then translate, as functions of step-start_step.

    Motion expressions use s as their coordinate. Derivatives are energy
    per step; physical velocities require a known timestep conversion.
    """

    region: object
    displacement: tuple = (0.,0.,0.)
    origin: tuple = (0.,0.,0.)
    axis: tuple = (0.,0.,1.)
    angle: object = 0.
    parameters: tuple = ()
    start_step: int = 0
    _unit: tuple = field(init=False,repr=False,compare=False)
    _motion: tuple = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .regions import REGIONS,region_from_spec
        if isinstance(self.region,dict):
            object.__setattr__(self,'region',region_from_spec(self.region))
        if type(self.region) not in tuple(REGIONS.values()) or type(self.region) is MovingRegion:
            raise ValueError('moving regions need a supported region without a direct nested motion')
        object.__setattr__(self,'origin',_vector(self.origin,'rotation origin'))
        object.__setattr__(self,'axis',_vector(self.axis,'rotation axis'))
        scale = max(map(abs,self.axis))
        if not scale:
            raise ValueError('rotation axis must be nonzero')
        scaled = tuple(v/scale for v in self.axis)
        length = hypot(*scaled)
        object.__setattr__(self,'_unit',tuple(v/length for v in scaled))
        if type(self.start_step) is not int or self.start_step < 0:
            raise ValueError('motion start_step must be a nonnegative integer')
        displacement = tuple(self.displacement)
        if len(displacement) != 3:
            raise ValueError('motion displacement needs three numbers or formulas')
        parameters = RadialExpression('0',self.parameters,coordinate='s').parameters
        object.__setattr__(self,'parameters',parameters)
        motion,normalized = [],[]
        for value in (*displacement,self.angle):
            if isinstance(value,str):
                motion.append(RadialExpression(value,parameters,coordinate='s'))
                normalized.append(value)
            else:
                _number(value,'motion value')
                motion.append(None)
                normalized.append(float(value))
        object.__setattr__(self,'displacement',tuple(normalized[:3]))
        object.__setattr__(self,'angle',normalized[3])
        object.__setattr__(self,'_motion',tuple(motion))

    def _sample(self,step):
        if type(step) is not int or step < 0:
            raise ValueError('region motion needs a nonnegative integer step')
        try:
            s = float(step-self.start_step)
        except OverflowError as exc:
            raise ValueError('motion step exceeds the finite range') from exc
        values = tuple((formula.at(s,0.) if formula is not None else (value,0.))
            for value,formula in zip((*self.displacement,self.angle),self._motion))
        translation = tuple(v[0] for v in values[:3])
        translation_rate = tuple(v[1] for v in values[:3])
        angle,angle_rate = values[3]
        return translation,translation_rate,angle,angle_rate

    def pose(self,step):
        translation,translation_rate,angle,angle_rate=self._sample(step)
        c,t,v = cos(angle),sin(angle),2.*sin(angle/2.)**2
        x,y,z = self._unit
        rotation = ((c+x*x*v,x*y*v-z*t,x*z*v+y*t),
                    (y*x*v+z*t,c+y*y*v,y*z*v-x*t),
                    (z*x*v-y*t,z*y*v+x*t,c+z*z*v))
        return rotation,translation,translation_rate,angle_rate

    def contacts(self,point,*,step=0):
        point = _vector(point,'region contact point')
        rotation,translation,_,_ = self.pose(step)
        relative = tuple(x-o-d for x,o,d in zip(point,self.origin,translation))
        body = _multiply(tuple(zip(*rotation)),relative)
        local = tuple(x+o for x,o in zip(body,self.origin))
        return tuple((distance,_multiply(rotation,normal) if normal is not None else None)
                     for distance,normal in self.region.contacts(local,step=step))

    def velocity_per_step(self,point,step):
        _,translation,rate,angle_rate = self.pose(step)
        if angle_rate == 0.:
            return rate
        arm = tuple(x-o-d for x,o,d in zip(point,self.origin,translation))
        spin = _cross(self._unit,arm)
        velocity = tuple(v+angle_rate*w for v,w in zip(rate,spin))
        if not all(map(isfinite,velocity)):
            raise ValueError('region driving velocity exceeds the finite range')
        return velocity

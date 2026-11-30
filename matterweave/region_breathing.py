"""Prescribed radius changes of spherical and cylindrical region surfaces."""

from dataclasses import dataclass,field,replace

from .expressions import RadialExpression
from .interactions import _number


@dataclass(frozen=True)
class BreathingRegion:
    """A primitive with radius specified as a function of step-start_step."""
    region: object
    radius: object
    parameters: tuple = ()
    start_step: int = 0
    _formula: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .regions import SphereRegion,CylinderRegion,region_from_spec
        if isinstance(self.region,dict):object.__setattr__(self,'region',region_from_spec(self.region))
        if type(self.region) not in (SphereRegion,CylinderRegion):raise ValueError('breathing regions require a sphere or cylinder primitive')
        if type(self.start_step) is not int or self.start_step<0:raise ValueError('breathing start_step must be a nonnegative integer')
        parameters=RadialExpression('0',self.parameters,coordinate='s').parameters
        object.__setattr__(self,'parameters',parameters)
        if isinstance(self.radius,str):formula=RadialExpression(self.radius,parameters,coordinate='s')
        else:
            _number(self.radius,'breathing radius',positive=True);object.__setattr__(self,'radius',float(self.radius));formula=None
        object.__setattr__(self,'_formula',formula)
        self.sample(0)

    @property
    def side(self):return self.region.side

    def sample(self,step):
        if type(step) is not int or step<0:raise ValueError('breathing region needs a nonnegative integer step')
        try:value,rate=self._formula.at(float(step-self.start_step),0.) if self._formula is not None else (self.radius,0.)
        except OverflowError as exc:raise ValueError('breathing step exceeds the finite range') from exc
        _number(value,'breathing radius',positive=True)
        return value,rate

    def at_step(self,step):return replace(self.region,radius=self.sample(step)[0])

    def contacts(self,point,*,step=0):return self.at_step(step).contacts(point,step=step)

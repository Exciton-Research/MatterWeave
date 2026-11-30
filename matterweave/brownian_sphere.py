"""Spherical Brownian directors with geometric or projection rotation."""

from dataclasses import dataclass,field
from fractions import Fraction
import json
from math import atan2,cos,hypot,sin
from random import Random

from .brownian import _finite,_NAME as _POINT_NAME,_phase
from .brownian_body import BrownianBodyIntegrator,_unit_quaternion,_friction
from .integrators import CustomIntegrator,_encode_state
from .interactions import _number
from .rotation import matrix
from .core import vector


_NAME='matterweave.brownian-sphere-v1'


def _rng(state,parameters):
    if not isinstance(state,dict) or state.get('algorithm')!=_NAME:raise ValueError('Brownian sphere phase requires its registered algorithm')
    return _phase(dict(state,algorithm=_POINT_NAME),parameters)


@dataclass(frozen=True,init=False)
class BrownianSphereIntegrator(BrownianBodyIntegrator):
    rotation_axes: tuple = field(init=False)
    director: tuple
    rotation_style: str
    planar_rotation: bool

    def __init__(self,temperature,friction,rotational_friction,seed,*,rotational_temperature=None,distribution='uniform',particles=None,axes=(True,True,True),director=(1.,0.,0.),rotation_style='geometric',planar_rotation=False,max_atoms=1000000):
        friction=_friction(friction,'Brownian sphere translation friction');rotational_friction=_friction(rotational_friction,'Brownian sphere rotation friction')
        if len(set(friction))!=1 or len(set(rotational_friction))!=1:raise ValueError('Brownian sphere friction must be isotropic')
        if rotation_style not in ('geometric','projection'):raise ValueError('Brownian sphere rotation_style must be geometric or projection')
        if type(planar_rotation) is not bool:raise ValueError('Brownian sphere planar_rotation requires a boolean')
        direction=tuple(map(float,vector(director)));scale=max(map(abs,direction))
        if not scale:raise ValueError('Brownian sphere director requires a nonzero vector')
        for name,value in dict(director=direction,rotation_style=rotation_style,planar_rotation=planar_rotation).items():object.__setattr__(self,name,value)
        super().__init__(temperature,friction,rotational_friction,seed,rotational_temperature=rotational_temperature,distribution=distribution,particles=particles,axes=axes,rotation_axes=(False,False,True) if planar_rotation else (True,)*3,max_atoms=max_atoms)
        phase=dict(algorithm=_NAME,parameters=self.to_dict(),rng=Random(seed).getstate(),steps=0)
        CustomIntegrator.__init__(self,_NAME,self.initial_integrate,self.final_integrate,phase)

    def to_dict(self):
        result=super().to_dict();result.update(style='brownian_sphere',friction=self.friction[0],rotational_friction=self.rotational_friction[0],director=list(self.director),rotation_style=self.rotation_style,planar_rotation=self.planar_rotation);del result['rotation_axes'];return result

    def validate_state(self,state):
        super().validate_state(state)
        for i in range(len(state.ids)) if self.particles is None else self.particles:
            a,b,c=state.semiaxes[i]
            if not a or a!=b or b!=c:raise ValueError('Brownian sphere selected owners require equal positive semiaxes')

    def _rng_for(self,state):return _rng(state,self.to_dict())

    def _mobility_rotation(self,state,index,finite):return ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))

    def _torque_active(self,axis):return self.rotation_style=='projection' or self.rotation_axes[axis]

    def _rotate(self,quaternion,delta):
        if not any(delta):return quaternion
        if self.planar_rotation and self.rotation_style=='geometric':turn=delta
        else:
            rotation=matrix(quaternion);u=tuple(sum((Fraction(rotation[k][axis])*Fraction(self.director[axis]) for axis in range(3)),Fraction(0)) for k in range(3));dot=sum((a*b for a,b in zip(delta,u)),Fraction(0))/sum((a*a for a in u),Fraction(0));turn=tuple(a-dot*b for a,b in zip(delta,u))
        scale=max(map(abs,turn))
        if not scale:return quaternion
        norm=scale*Fraction(hypot(*(float(v/scale) for v in turn)));axis=tuple(v/norm for v in turn)
        if self.rotation_style=='geometric':angle=_finite(norm,'sphere rotation angle')
        else:
            bound=max(Fraction(1),norm);angle=atan2(float(norm/bound),float(1/bound))
        real=Fraction(cos(angle/2));a,b,c=(component*Fraction(sin(angle/2)) for component in axis);w,x,y,z=map(Fraction,quaternion);return _unit_quaternion((real*w-a*x-b*y-c*z,real*x+a*w+b*z-c*y,real*y-a*z+b*w+c*x,real*z+a*y-b*x+c*w))

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('Brownian sphere phase requires JSON') from exc
        previous=sphere_from_phase(_NAME,state)
        if previous.seed!=self.seed:return self._initial_json
        state['parameters']=self.to_dict();_rng(state,self.to_dict());return _encode_state(state)


def sphere_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style')!='brownian_sphere':raise ValueError('expected Brownian sphere settings')
    try:return BrownianSphereIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing Brownian sphere settings') from exc


def sphere_from_phase(name,state):
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('Brownian sphere phase requires an object')
    integrator=sphere_from_spec(state.get('parameters'));_rng(state,integrator.to_dict());return integrator

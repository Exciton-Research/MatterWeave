"""Point Brownian dynamics with a portable built-in integration phase."""

from dataclasses import dataclass,field
from fractions import Fraction
from itertools import islice
import json
from math import isfinite,ldexp,sqrt
from random import Random

from .gyration_spring import _particles
from .integrators import CustomIntegrator,_encode_state
from .registered_integrators import RegisteredIntegrator
from .interactions import _number
from .structure import _positive_integer


_NAME='matterweave.brownian-v1'


def _finite(value,label):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('Brownian '+label+' exceeds finite range') from exc
    if not isfinite(result):raise ValueError('Brownian '+label+' exceeds finite range')
    return result


def _sqrt_ratio(value):
    if not value:return 0.
    exponent=(value.numerator.bit_length()-value.denominator.bit_length())//2
    scaled=value/(Fraction(2)**(2*exponent))
    try:result=ldexp(sqrt(float(scaled)),exponent)
    except OverflowError as exc:raise ValueError('Brownian noise amplitude exceeds finite range') from exc
    if not isfinite(result):raise ValueError('Brownian noise amplitude exceeds finite range')
    return result


def _phase(value,parameters):
    if not isinstance(value,dict) or set(value)!= {'algorithm','parameters','rng','steps'} or value.get('algorithm')!=_NAME or value.get('parameters')!=parameters or type(value.get('steps')) is not int or value['steps']<0:raise ValueError('Brownian integration phase does not match its settings')
    state=value['rng']
    if not isinstance(state,(tuple,list)) or len(state)!=3 or type(state[0]) is not int or state[0]!=3 or not isinstance(state[1],(tuple,list)) or len(state[1])!=625 or any(type(x) is not int or not 0<=x<=4294967295 for x in state[1][:-1]) or type(state[1][-1]) is not int or not 0<=state[1][-1]<=624:raise ValueError('Brownian integration phase has an invalid random state')
    if state[2] is not None:_number(state[2],'Brownian cached Gaussian')
    rng=Random(0)
    try:rng.setstate((3,tuple(state[1]),state[2]))
    except (TypeError,ValueError) as exc:raise ValueError('Brownian integration phase has an invalid random state') from exc
    return rng


@dataclass(frozen=True,init=False)
class BrownianIntegrator(RegisteredIntegrator):
    name: str = field(init=False,default=_NAME)
    initial_state: object = field(init=False,repr=False)
    temperature: float
    friction: float
    seed: int
    distribution: str
    particles: tuple
    axes: tuple
    max_atoms: int
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    dissipates_energy=True

    def __init__(self,temperature,friction,seed,*,distribution='uniform',particles=None,axes=(True,True,True),max_atoms=1000000):
        _number(temperature,'Brownian temperature',nonnegative=True);_number(friction,'Brownian friction',positive=True);seed=_positive_integer(seed,'Brownian seed');limit=_positive_integer(max_atoms,'max_atoms')
        if distribution not in ('uniform','gaussian','none'):raise ValueError('Brownian distribution must be uniform, gaussian or none')
        try:axes=tuple(islice(iter(axes),4))
        except TypeError as exc:raise ValueError('Brownian axes require three boolean values') from exc
        if len(axes)!=3 or any(type(value) is not bool for value in axes):raise ValueError('Brownian axes require three boolean values')
        for name,value in dict(temperature=float(temperature),friction=float(friction),seed=seed,distribution=distribution,particles=_particles(particles,limit),axes=axes,max_atoms=limit).items():object.__setattr__(self,name,value)
        parameters=self.to_dict();phase=dict(algorithm=_NAME,parameters=parameters,rng=Random(seed).getstate(),steps=0)
        def initial(context,state):
            import numpy as np
            count=len(context.positions)
            if not 1<=count<=self.max_atoms:raise ValueError('Brownian owner count exceeds max_atoms')
            selected=tuple(range(count)) if self.particles is None else self.particles
            if any(not 0<=pid<count for pid in selected):raise ValueError('Brownian selection contains missing owner rows')
            rng=_phase(state,json.loads(json.dumps(self.to_dict())));dt=Fraction(float(context.dt));friction=Fraction(self.friction)
            amplitude=_sqrt_ratio(Fraction(24 if self.distribution=='uniform' else 2)*Fraction(self.temperature)/(dt*friction)) if self.distribution!='none' and selected and any(self.axes) else 0.
            positions=np.array(context.positions,dtype=float,copy=True);velocities=np.array(context.velocities,dtype=float,copy=True)
            for i in selected:
                for k,active in enumerate(self.axes):
                    if not active:velocities[i,k]=0.;continue
                    noise=rng.random()-.5 if self.distribution=='uniform' else rng.gauss(0.,1.) if self.distribution=='gaussian' else 0.
                    velocity=Fraction(float(context.forces[i,k]))/friction+Fraction(amplitude)*Fraction(noise);positions[i,k]=_finite(Fraction(float(context.positions[i,k]))+dt*velocity,'coordinate');velocities[i,k]=_finite(velocity,'drift velocity')
            return positions,velocities,dict(algorithm=_NAME,parameters=self.to_dict(),rng=rng.getstate(),steps=state['steps']+1)
        def final(context,state):return context.velocities,state
        super().__init__(_NAME,initial,final,phase)

    def validate_rows(self,count):
        if not 1<=count<=self.max_atoms:raise ValueError('Brownian owner count exceeds max_atoms')
        if self.particles is not None and any(not 0<=pid<count for pid in self.particles):raise ValueError('Brownian selection contains missing owner rows')

    def to_dict(self):
        return dict(style='brownian',temperature=self.temperature,friction=self.friction,seed=self.seed,distribution=self.distribution,particles=None if self.particles is None else list(self.particles),axes=list(self.axes),max_atoms=self.max_atoms)

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('Brownian integration phase requires JSON data') from exc
        previous=brownian_from_phase(_NAME,state)
        if previous.seed!=self.seed:return self._initial_json
        state['parameters']=self.to_dict();_phase(state,self.to_dict());return _encode_state(state)


def brownian_from_spec(spec):
    if isinstance(spec,dict) and spec.get('style')=='brownian_sphere':
        from .brownian_sphere import sphere_from_spec
        return sphere_from_spec(spec)
    if isinstance(spec,dict) and spec.get('style')=='brownian_body':
        from .brownian_body import body_from_spec
        return body_from_spec(spec)
    if not isinstance(spec,dict) or spec.get('style')!='brownian':raise ValueError('expected a Brownian integrator settings object')
    try:return BrownianIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing Brownian integrator settings') from exc


def brownian_from_phase(name,state):
    if name=='matterweave.brownian-sphere-v1':
        from .brownian_sphere import sphere_from_phase
        return sphere_from_phase(name,state)
    if name=='matterweave.brownian-body-v1':
        from .brownian_body import body_from_phase
        return body_from_phase(name,state)
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('Brownian integration phase requires an object')
    integrator=brownian_from_spec(state.get('parameters'))
    if integrator.name!=name:raise ValueError('Brownian integration phase has the wrong registered algorithm')
    _phase(state,integrator.to_dict());return integrator

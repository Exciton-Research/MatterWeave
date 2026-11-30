"""Uniform-acceptance force-biased Monte Carlo with portable proposal state."""

from dataclasses import dataclass,field
from fractions import Fraction
import json
from math import ldexp,sqrt
from random import Random
from types import SimpleNamespace

from .brownian import _NAME as _POINT_NAME,_phase as _random_phase
from .canonical_rescale import _decay
from .fast_forward_langevin import _finite
from .group_rotation import group_rotation
from .gyration_spring import _particles
from .integrators import CustomIntegrator,_encode_state
from .interactions import _number
from .structure import _positive_integer
from .registered_integrators import RegisteredIntegrator


_NAME='matterweave.tfmc-v1'


def _quarter_root(value):
    exponent=(value.numerator.bit_length()-value.denominator.bit_length())//4;scaled=value/Fraction(1<<4*exponent) if exponent>=0 else value*(1<<(-4*exponent));return ldexp(sqrt(sqrt(float(scaled))),exponent)


def _acceptance(xi,gamma):
    if not gamma:return 1-abs(xi)
    z=xi if gamma>0 else -xi;g=abs(gamma);denominator=_decay(2*g)[1]
    if z>=0:return _decay(2*g*(1-z))[1]/denominator
    return _decay(-2*g*z)[0]*_decay(2*g*(1+z))[1]/denominator


def _rng(state,model,half=0):
    if not isinstance(state,dict) or set(state)!={'algorithm','parameters','rng','steps','half','owners','attempts'} or state.get('algorithm')!=_NAME or type(state.get('half')) is not int or state['half']!=half or type(state.get('owners')) is not int or not 0<=state['owners']<=model.max_atoms or type(state.get('attempts')) is not int or state['attempts']<0:raise ValueError('tfMC phase has an invalid algorithm, owners, attempts or half step')
    if not state['owners'] and (state['steps'] or half or state['attempts']):raise ValueError('tfMC uninitialized phase requires initial progress')
    if not state['steps'] and not half and state['attempts']:raise ValueError('tfMC initial phase cannot contain proposal attempts')
    return _random_phase(dict(algorithm=_POINT_NAME,parameters=state['parameters'],rng=state['rng'],steps=state['steps']),model.to_dict())


@dataclass(frozen=True,init=False)
class TFMCIntegrator(RegisteredIntegrator):
    name: str = field(init=False,default=_NAME)
    initial_state: object = field(init=False,repr=False)
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    delta: float
    temperature: float
    seed: int
    particles: tuple
    com_axes: tuple
    remove_rotation: bool
    eigen_tolerance: float
    max_trials: int
    max_atoms: int
    _expected_owners: object = field(init=False,repr=False,compare=False,default=None)
    dissipates_energy=True
    sampling_only=True

    def __init__(self,delta,temperature,seed,*,particles=None,com_axes=(False,False,False),remove_rotation=False,eigen_tolerance=1e-12,max_trials=1000000,max_atoms=1000000):
        _number(delta,'tfMC delta',positive=True);_number(temperature,'tfMC temperature',positive=True);seed=_positive_integer(seed,'tfMC seed');limit=_positive_integer(max_atoms,'max_atoms');trials=_positive_integer(max_trials,'tfMC max_trials');_number(eigen_tolerance,'tfMC inertia tolerance',nonnegative=True)
        if eigen_tolerance>=1:raise ValueError('tfMC inertia tolerance must be smaller than one')
        try:axes=tuple(com_axes)
        except TypeError as exc:raise ValueError('tfMC com_axes requires three booleans') from exc
        if len(axes)!=3 or any(type(v) is not bool for v in axes) or type(remove_rotation) is not bool:raise ValueError('tfMC COM axes and rotation flag require booleans')
        for key,value in dict(delta=float(delta),temperature=float(temperature),seed=seed,particles=_particles(particles,limit),com_axes=axes,remove_rotation=remove_rotation,eigen_tolerance=float(eigen_tolerance),max_trials=trials,max_atoms=limit,_expected_owners=None).items():object.__setattr__(self,key,value)
        phase=dict(algorithm=_NAME,parameters=self.to_dict(),rng=Random(seed).getstate(),steps=0,half=0,owners=0,attempts=0)
        def initial(context,state):
            import numpy as np
            rng=_rng(state,self);self.validate_rows(len(context.positions));position=np.array(context.positions,dtype=float,copy=True);selected=tuple(self._rows(len(position)));attempts=state['attempts']
            if selected:
                mass=[Fraction(float(context.masses[i,0])) for i in selected];minimum=min(mass);displacement=[]
                for i,m in zip(selected,mass):
                    bound=Fraction(self.delta)*Fraction(_quarter_root(minimum/m));row=[]
                    for axis in range(3):
                        gamma=Fraction(float(context.forces[i,axis]))*bound/(2*Fraction(self.temperature))
                        for trial in range(self.max_trials):
                            xi=Fraction(2*rng.random()-1);threshold=Fraction(rng.random());attempts+=1
                            if _acceptance(xi,gamma)>=threshold:break
                        else:raise ValueError('tfMC proposal exceeded max_trials')
                        move=bound*xi;row.append(move);position[i,axis]=_finite(Fraction(float(position[i,axis]))+move,'tfMC coordinate')
                    displacement.append(row)
                total=sum(mass,Fraction(0))
                if any(self.com_axes):
                    center=tuple(sum((m*row[axis] for m,row in zip(mass,displacement)),Fraction(0))/total for axis in range(3))
                    for i in selected:position[i]=tuple(_finite(Fraction(float(value))-(center[axis] if self.com_axes[axis] else 0),'tfMC COM-corrected coordinate') for axis,value in enumerate(position[i]))
                if self.remove_rotation:
                    view=SimpleNamespace(ids=tuple(range(len(selected))),masses=tuple(map(float,mass)),positions=tuple(tuple(map(float,position[i])) for i in selected),velocities=tuple(tuple(_finite(v,'tfMC displacement') for v in row) for row in displacement));rotation=group_rotation(view,eigen_tolerance=self.eigen_tolerance,max_atoms=self.max_atoms);omega=tuple(Fraction(v) for v in rotation.angular_velocity);center=tuple(sum((m*Fraction(float(position[i,axis])) for i,m in zip(selected,mass)),Fraction(0))/total for axis in range(3))
                    for i in selected:
                        arm=tuple(Fraction(float(value))-c for value,c in zip(position[i],center));cross=(omega[1]*arm[2]-omega[2]*arm[1],omega[2]*arm[0]-omega[0]*arm[2],omega[0]*arm[1]-omega[1]*arm[0]);position[i]=tuple(_finite(Fraction(float(value))-correction,'tfMC rotation-corrected coordinate') for value,correction in zip(position[i],cross))
            return position,np.array(context.velocities,dtype=float,copy=True),dict(state,rng=rng.getstate(),attempts=attempts,half=1)
        def final(context,state):
            import numpy as np
            _rng(state,self,half=1);return np.array(context.velocities,dtype=float,copy=True),dict(state,half=0,steps=state['steps']+1)
        CustomIntegrator.__init__(self,_NAME,initial,final,phase)

    def _rows(self,count):return range(count) if self.particles is None else self.particles

    def validate_rows(self,count):
        if not 1<=count<=self.max_atoms:raise ValueError('tfMC owner count exceeds max_atoms')
        if self.particles is not None and any(i>=count for i in self.particles):raise ValueError('tfMC selection contains missing owner rows')
        if self._expected_owners is not None and self._expected_owners!=count:raise ValueError('tfMC saved owner count does not match physical owners')

    def to_dict(self):
        return dict(style='tfmc',delta=self.delta,temperature=self.temperature,seed=self.seed,particles=None if self.particles is None else list(self.particles),com_axes=list(self.com_axes),remove_rotation=self.remove_rotation,eigen_tolerance=self.eigen_tolerance,max_trials=self.max_trials,max_atoms=self.max_atoms)

    def prepare_phase(self,context,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('tfMC phase requires JSON') from exc
        _rng(state,self);count=len(context.positions);self.validate_rows(count)
        if state['owners']:
            if state['owners']!=count:raise ValueError('tfMC phase does not match physical owners')
            return encoded
        return _encode_state(dict(state,owners=count))

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('tfMC phase requires JSON') from exc
        previous=tfmc_from_phase(_NAME,state)
        if previous.seed!=self.seed:return self._initial_json
        state['parameters']=self.to_dict();_rng(state,self);return _encode_state(state)


def tfmc_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style')!='tfmc':raise ValueError('expected tfMC integrator settings')
    try:return TFMCIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing tfMC settings') from exc


def tfmc_from_phase(name,state):
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('tfMC phase requires an object')
    model=tfmc_from_spec(state.get('parameters'));_rng(state,model);object.__setattr__(model,'_expected_owners',state['owners'] or None);return model


def tfmc_attempts(frame):
    try:state=json.loads(frame.integrator_state)
    except (AttributeError,TypeError,ValueError) as exc:raise ValueError('tfMC attempts require a completed tfMC frame') from exc
    model=tfmc_from_phase(getattr(getattr(frame,'settings',None),'integrator_name',None),state)
    if model is None or not state['owners']:raise ValueError('tfMC attempts require an initialized phase')
    model.validate_rows(len(frame.positions));return state['attempts']

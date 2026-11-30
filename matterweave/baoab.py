"""BAOAB point dynamics with mass-weighted noise projection and portable heat."""

from dataclasses import dataclass,field
from fractions import Fraction
import json
from math import isfinite
from random import Random

from .brownian import _NAME as _POINT_NAME,_phase,_sqrt_ratio
from .canonical_rescale import _decay
from .gyration_spring import _particles
from .integrators import CustomIntegrator,_encode_state
from .interactions import _number
from .registered_integrators import RegisteredIntegrator
from .structure import _positive_integer
from .temperature_rescale import TemperatureRescale


_NAME='matterweave.baoab-v1'


def _finite(value,label):
    try:result=float(value)
    except OverflowError as exc:raise ValueError(label+' exceeds finite range') from exc
    if not isfinite(result):raise ValueError(label+' exceeds finite range')
    return result


def _root(value):
    try:return _sqrt_ratio(value)
    except ValueError as exc:raise ValueError('BAOAB noise amplitude exceeds finite range') from exc


def _rng(state,parameters,half=0):
    if not isinstance(state,dict) or set(state)!={'algorithm','parameters','rng','steps','heat','half'} or state.get('algorithm')!=_NAME or type(state.get('half')) is not int or state['half']!=half:raise ValueError('BAOAB integration phase has an invalid algorithm or half step')
    _number(state['heat'],'BAOAB thermostat heat');return _phase(dict(algorithm=_POINT_NAME,parameters=state['parameters'],rng=state['rng'],steps=state['steps']),parameters)


@dataclass(frozen=True,init=False)
class BAOABIntegrator(RegisteredIntegrator):
    name: str = field(init=False,default=_NAME)
    initial_state: object = field(init=False,repr=False)
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    temperature: object
    damping_time: float
    seed: int
    zero: bool
    particles: tuple
    final_temperature: object
    ramp_steps: object
    start_step: int
    step_offset: int
    parameters: tuple
    max_atoms: int
    _target: object = field(init=False,repr=False,compare=False)
    dissipates_energy=True
    protocol_absolute_steps=True

    def __init__(self,temperature,damping_time,seed,*,zero=False,particles=None,final_temperature=None,ramp_steps=None,start_step=0,step_offset=0,parameters=(),max_atoms=1000000):
        _number(damping_time,'BAOAB damping time',positive=True);seed=_positive_integer(seed,'BAOAB seed');limit=_positive_integer(max_atoms,'max_atoms');selected=_particles(particles,limit)
        if type(zero) is not bool:raise ValueError('BAOAB zero must be a boolean')
        if type(step_offset) is not int or step_offset<0:raise ValueError('BAOAB step_offset requires a nonnegative integer')
        control=TemperatureRescale(temperature,final_temperature=final_temperature,ramp_steps=ramp_steps,start_step=start_step,parameters=parameters,max_atoms=limit)
        for key in ('temperature','final_temperature','ramp_steps','start_step','parameters'):object.__setattr__(self,key,getattr(control,key))
        for key,value in dict(damping_time=float(damping_time),seed=seed,zero=zero,particles=selected,step_offset=step_offset,max_atoms=limit,_target=control).items():object.__setattr__(self,key,value)
        phase=dict(algorithm=_NAME,parameters=self.to_dict(),rng=Random(seed).getstate(),steps=0,heat=0.,half=0)
        def initial(context,state):
            import numpy as np
            self.validate_rows(len(context.positions));rng=_rng(state,self.to_dict());position=np.array(context.positions,dtype=float,copy=True);velocity=np.array(context.velocities,dtype=float,copy=True);half=Fraction(float(context.dt))/2
            for i in self._rows(len(position)):
                mass=Fraction(float(context.masses[i,0]));velocity[i]=tuple(_finite(Fraction(float(v))+half*Fraction(float(force))/mass,'BAOAB kick velocity') for v,force in zip(velocity[i],context.forces[i]));position[i]=tuple(_finite(Fraction(float(x))+half*Fraction(float(v)),'BAOAB coordinate') for x,v in zip(position[i],velocity[i]))
            velocity,heat=self._sweep(velocity,context.masses,context.dt,context.step,rng,state['heat'])
            for i in self._rows(len(position)):position[i]=tuple(_finite(Fraction(float(x))+half*Fraction(float(v)),'BAOAB coordinate') for x,v in zip(position[i],velocity[i]))
            return position,velocity,dict(state,rng=rng.getstate(),heat=heat,half=1)
        def final(context,state):
            import numpy as np
            rng=_rng(state,self.to_dict(),half=1);velocity=np.array(context.velocities,dtype=float,copy=True);half=Fraction(float(context.dt))/2
            for i in self._rows(len(velocity)):
                mass=Fraction(float(context.masses[i,0]));velocity[i]=tuple(_finite(Fraction(float(v))+half*Fraction(float(force))/mass,'BAOAB kick velocity') for v,force in zip(velocity[i],context.forces[i]))
            return velocity,dict(state,rng=rng.getstate(),half=0,steps=state['steps']+1)
        CustomIntegrator.__init__(self,_NAME,initial,final,phase)

    def _rows(self,count):return range(count) if self.particles is None else self.particles

    def validate_rows(self,count):
        if not 1<=count<=self.max_atoms:raise ValueError('BAOAB owner count exceeds max_atoms')
        if self.particles is not None and any(i>=count for i in self.particles):raise ValueError('BAOAB selection contains missing owner rows')

    def to_dict(self):
        return dict(style='baoab',temperature=self.temperature,damping_time=self.damping_time,seed=self.seed,zero=self.zero,particles=None if self.particles is None else list(self.particles),final_temperature=self.final_temperature,ramp_steps=self.ramp_steps,start_step=self.start_step,step_offset=self.step_offset,parameters=[list(row) for row in self.parameters],max_atoms=self.max_atoms)

    def _sweep(self,velocities,masses,dt,step,rng,heat):
        import numpy as np
        chosen=tuple(self._rows(len(velocities)));result=np.array(velocities,dtype=float,copy=True)
        if not chosen:return result,heat
        target=self._target.target(step+self.step_offset);carry,_unused=_decay(Fraction(float(dt))/Fraction(self.damping_time));variance=1-carry*carry;mass={i:Fraction(float(masses[i,0])) for i in chosen};noise={}
        for i in chosen:
            amplitude=Fraction(0) if self.zero and len(chosen)==1 else Fraction(_root(variance*Fraction(target)/mass[i]));noise[i]=tuple(amplitude*Fraction(rng.gauss(0.,1.)) for _ in range(3))
        total=sum(mass.values(),Fraction(0));correction=tuple(sum((mass[i]*noise[i][axis] for i in chosen),Fraction(0))/total for axis in range(3)) if self.zero else (Fraction(0),)*3;delta=Fraction(0)
        for i in chosen:
            old=tuple(Fraction(float(v)) for v in velocities[i]);new=tuple(_finite(carry*v+n-bias,'BAOAB bath velocity') for v,n,bias in zip(old,noise[i],correction));result[i]=new;delta+=mass[i]*sum((a*a-Fraction(b)*Fraction(b) for a,b in zip(old,new)),Fraction(0))/2
        return result,_finite(Fraction(float(heat))+delta,'BAOAB thermostat heat')

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('BAOAB integration phase requires JSON') from exc
        old=baoab_from_phase(_NAME,state)
        if old.seed!=self.seed:return self._initial_json
        state['parameters']=self.to_dict();_rng(state,self.to_dict());return _encode_state(state)


def baoab_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style')!='baoab':raise ValueError('expected BAOAB Langevin integrator settings')
    try:return BAOABIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing BAOAB Langevin settings') from exc


def baoab_from_phase(name,state):
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('BAOAB integration phase requires an object')
    model=baoab_from_spec(state.get('parameters'));_rng(state,model.to_dict());return model


def baoab_heat(frame):
    try:state=json.loads(frame.integrator_state)
    except (AttributeError,TypeError,ValueError) as exc:raise ValueError('BAOAB heat requires a completed BAOAB frame') from exc
    name=getattr(getattr(frame,'settings',None),'integrator_name',None)
    if baoab_from_phase(name,state) is None:raise ValueError('BAOAB heat requires its registered integration phase')
    return state['heat']

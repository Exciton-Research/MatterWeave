"""Fast-forward Langevin OU/Verlet/OU dynamics with portable noise and heat."""

from dataclasses import dataclass,field
from fractions import Fraction
import json
from math import hypot,isfinite
from random import Random

from .brownian import _NAME as _POINT_NAME,_phase,_sqrt_ratio
from .canonical_rescale import _decay
from .gyration_spring import _particles
from .integrators import CustomIntegrator,_encode_state
from .interactions import _number
from .registered_integrators import RegisteredIntegrator
from .structure import _positive_integer
from .temperature_rescale import TemperatureRescale


_NAME='matterweave.ffl-v1'


def _finite(value,label):
    try:result=float(value)
    except OverflowError as exc:raise ValueError(label+' exceeds finite range') from exc
    if not isfinite(result):raise ValueError(label+' exceeds finite range')
    return result


def _root(value):
    try:return _sqrt_ratio(value)
    except ValueError as exc:raise ValueError('fast-forward noise amplitude exceeds finite range') from exc


def _rng(state,parameters,half=0):
    if not isinstance(state,dict) or set(state)!={'algorithm','parameters','rng','steps','heat','half'} or state.get('algorithm')!=_NAME or type(state.get('half')) is not int or state['half']!=half:raise ValueError('fast-forward integration phase has an invalid algorithm or half step')
    _number(state['heat'],'fast-forward thermostat heat');return _phase(dict(algorithm=_POINT_NAME,parameters=state['parameters'],rng=state['rng'],steps=state['steps']),parameters)


def _norm(values):
    scale=max(map(abs,values))
    return scale*Fraction(hypot(*(float(v/scale) for v in values))) if scale else Fraction(0)


def _flip(old,candidate,mode):
    if mode=='hard':return tuple(-new if first*new<0 else new for first,new in zip(old,candidate))
    if mode=='soft':
        dot=sum((a*b for a,b in zip(old,candidate)),Fraction(0));square=sum((a*a for a in old),Fraction(0))
        return tuple(new-2*dot*first/square for first,new in zip(old,candidate)) if dot<0 else candidate
    if mode=='rescale':
        norm=_norm(old)
        if norm:
            length=_norm(candidate);return tuple(value*length/norm for value in old)
    return candidate


@dataclass(frozen=True,init=False)
class FastForwardLangevinIntegrator(RegisteredIntegrator):
    name: str = field(init=False,default=_NAME)
    initial_state: object = field(init=False,repr=False)
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    temperature: object
    damping_time: float
    seed: int
    flip: str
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

    def __init__(self,temperature,damping_time,seed,*,flip='rescale',particles=None,final_temperature=None,ramp_steps=None,start_step=0,step_offset=0,parameters=(),max_atoms=1000000):
        _number(damping_time,'fast-forward damping time',positive=True);seed=_positive_integer(seed,'fast-forward seed');limit=_positive_integer(max_atoms,'max_atoms');selected=_particles(particles,limit)
        if flip not in ('rescale','no_flip','hard','soft'):raise ValueError('fast-forward flip must be rescale, no_flip, hard or soft')
        if type(step_offset) is not int or step_offset<0:raise ValueError('fast-forward step_offset requires a nonnegative integer')
        control=TemperatureRescale(temperature,final_temperature=final_temperature,ramp_steps=ramp_steps,start_step=start_step,parameters=parameters,max_atoms=limit)
        for key in ('temperature','final_temperature','ramp_steps','start_step','parameters'):object.__setattr__(self,key,getattr(control,key))
        for key,value in dict(damping_time=float(damping_time),seed=seed,flip=flip,particles=selected,step_offset=step_offset,max_atoms=limit,_target=control).items():object.__setattr__(self,key,value)
        phase=dict(algorithm=_NAME,parameters=self.to_dict(),rng=Random(seed).getstate(),steps=0,heat=0.,half=0)
        def initial(context,state):
            import numpy as np
            self.validate_rows(len(context.positions));rng=_rng(state,self.to_dict());velocity,heat=self._sweep(context.velocities,context.masses,context.dt,context.step,rng,state['heat']);position=np.array(context.positions,dtype=float,copy=True);half=Fraction(float(context.dt))/2
            for i in self._rows(len(position)):
                mass=Fraction(float(context.masses[i,0]));velocity[i]=tuple(_finite(Fraction(float(v))+half*Fraction(float(force))/mass,'fast-forward kick velocity') for v,force in zip(velocity[i],context.forces[i]));position[i]=tuple(_finite(Fraction(float(x))+2*half*Fraction(float(v)),'fast-forward coordinate') for x,v in zip(position[i],velocity[i]))
            return position,velocity,dict(state,rng=rng.getstate(),heat=heat,half=1)
        def final(context,state):
            import numpy as np
            rng=_rng(state,self.to_dict(),half=1);velocity=np.array(context.velocities,dtype=float,copy=True);half=Fraction(float(context.dt))/2
            for i in self._rows(len(velocity)):
                mass=Fraction(float(context.masses[i,0]));velocity[i]=tuple(_finite(Fraction(float(v))+half*Fraction(float(force))/mass,'fast-forward kick velocity') for v,force in zip(velocity[i],context.forces[i]))
            velocity,heat=self._sweep(velocity,context.masses,context.dt,context.step,rng,state['heat']);return velocity,dict(state,rng=rng.getstate(),heat=heat,half=0,steps=state['steps']+1)
        CustomIntegrator.__init__(self,_NAME,initial,final,phase)

    def _rows(self,count):return range(count) if self.particles is None else self.particles

    def validate_rows(self,count):
        if not 1<=count<=self.max_atoms:raise ValueError('fast-forward owner count exceeds max_atoms')
        if self.particles is not None and any(i>=count for i in self.particles):raise ValueError('fast-forward selection contains missing owner rows')

    def to_dict(self):
        return dict(style='ffl',temperature=self.temperature,damping_time=self.damping_time,seed=self.seed,flip=self.flip,particles=None if self.particles is None else list(self.particles),final_temperature=self.final_temperature,ramp_steps=self.ramp_steps,start_step=self.start_step,step_offset=self.step_offset,parameters=[list(row) for row in self.parameters],max_atoms=self.max_atoms)

    def _sweep(self,velocities,masses,dt,step,rng,heat):
        import numpy as np
        chosen=self._rows(len(velocities));result=np.array(velocities,dtype=float,copy=True)
        if not chosen:return result,heat
        target=self._target.target(step-1+self.step_offset);carry,_unused=_decay(Fraction(float(dt))/(2*Fraction(self.damping_time)));variance=1-carry*carry;delta=Fraction(0)
        for i in chosen:
            mass=Fraction(float(masses[i,0]));amplitude=Fraction(_root(variance*Fraction(target)/mass));old=tuple(Fraction(float(v)) for v in velocities[i]);candidate=tuple(carry*v+amplitude*Fraction(rng.gauss(0.,1.)) for v in old);new=tuple(_finite(value,'fast-forward bath velocity') for value in _flip(old,candidate,self.flip));result[i]=new;delta+=mass*sum((a*a-Fraction(b)*Fraction(b) for a,b in zip(old,new)),Fraction(0))/2
        return result,_finite(Fraction(float(heat))+delta,'fast-forward thermostat heat')

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('fast-forward integration phase requires JSON') from exc
        old=ffl_from_phase(_NAME,state)
        if old.seed!=self.seed:return self._initial_json
        state['parameters']=self.to_dict();_rng(state,self.to_dict());return _encode_state(state)


def ffl_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style')!='ffl':raise ValueError('expected fast-forward Langevin integrator settings')
    try:return FastForwardLangevinIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing fast-forward Langevin settings') from exc


def ffl_from_phase(name,state):
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('fast-forward integration phase requires an object')
    model=ffl_from_spec(state.get('parameters'));_rng(state,model.to_dict());return model


def fast_forward_heat(frame):
    try:state=json.loads(frame.integrator_state)
    except (AttributeError,TypeError,ValueError) as exc:raise ValueError('fast-forward heat requires a completed fast-forward frame') from exc
    name=getattr(getattr(frame,'settings',None),'integrator_name',None)
    if ffl_from_phase(name,state) is None:raise ValueError('fast-forward heat requires its registered integration phase')
    return state['heat']

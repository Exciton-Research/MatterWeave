"""Selected-row force-free drift and displacement-limited Verlet integration."""

from dataclasses import dataclass,field
from fractions import Fraction
import json
from math import isfinite,sqrt

from .fast_forward_langevin import _finite,_norm
from .gyration_spring import _particles
from .integrators import CustomIntegrator,_encode_state
from .interactions import _number
from .registered_integrators import RegisteredIntegrator
from .structure import _positive_integer


_FREE='matterweave.force-free-v1'
_LIMIT='matterweave.displacement-limit-v1'


def _phase(state,model,half=0):
    if not isinstance(state,dict) or set(state)!={'algorithm','parameters','steps','half','owners','events'} or state.get('algorithm')!=model.name or state.get('parameters')!=model.to_dict() or type(state.get('steps')) is not int or state['steps']<0 or type(state.get('half')) is not int or state['half']!=half or type(state.get('owners')) is not int or not 0<=state['owners']<=model.max_atoms or type(state.get('events')) is not int or state['events']<0:raise ValueError('Verlet integration phase has invalid settings or progress')
    if not state['owners'] and (state['steps'] or half or state['events']):raise ValueError('Verlet uninitialized phase requires initial progress')
    if state['events']>2*state['owners']*(state['steps']+half) or not model._limited and state['events']:raise ValueError('Verlet integration phase has invalid limit events')


def _limit(candidate,bound):
    try:rounded=tuple(_finite(v,'displacement-limited velocity') for v in candidate);speed=(rounded[0]*rounded[0]+rounded[1]*rounded[1])+rounded[2]*rounded[2];maximum=float(bound);square=maximum*maximum
    except (ValueError,OverflowError):rounded=None;speed=square=float('inf')
    if rounded is not None and isfinite(speed) and isfinite(square) and square>0:
        if speed<=square:return rounded,False
        ratio=square/speed
        if ratio:
            scale=sqrt(ratio);return tuple(value*scale for value in rounded),True
    if rounded is not None:candidate=tuple(Fraction(v) for v in rounded)
    if sum((v*v for v in candidate),Fraction(0))<=bound*bound:return tuple(_finite(v,'displacement-limited velocity') for v in candidate),False
    norm=_norm(candidate);return tuple(_finite(v*bound/norm,'displacement-limited velocity') for v in candidate),True


def _install(model,particles,max_atoms):
    limit=_positive_integer(max_atoms,'max_atoms');object.__setattr__(model,'max_atoms',limit);object.__setattr__(model,'particles',_particles(particles,limit));object.__setattr__(model,'_expected_owners',None);phase=dict(algorithm=model.name,parameters=model.to_dict(),steps=0,half=0,owners=0,events=0)
    def kick(context,state,half):
        import numpy as np
        _phase(state,model,half=half);velocity=np.array(context.velocities,dtype=float,copy=True);events=state['events']
        if model._limited:
            chosen=tuple(model._rows(len(velocity)));duration=Fraction(float(context.dt))/2;bound=Fraction(model.max_displacement)/Fraction(float(context.dt))
            for i in chosen:
                mass=Fraction(float(context.masses[i,0]));candidate=tuple(Fraction(float(v))+duration*Fraction(float(f))/mass for v,f in zip(velocity[i],context.forces[i]));velocity[i],clipped=_limit(candidate,bound);events+=int(clipped)
        return velocity,events
    def initial(context,state):
        import numpy as np
        model.validate_rows(len(context.positions));velocity,events=kick(context,state,0);position=np.array(context.positions,dtype=float,copy=True);duration=Fraction(float(context.dt))
        for i in model._rows(len(position)):position[i]=tuple(_finite(Fraction(float(x))+duration*Fraction(float(v)),'Verlet coordinate') for x,v in zip(position[i],velocity[i]))
        return position,velocity,dict(state,events=events,half=1)
    def final(context,state):
        velocity,events=kick(context,state,1);return velocity,dict(state,events=events,half=0,steps=state['steps']+1)
    CustomIntegrator.__init__(model,model.name,initial,final,phase)


class _Verlet(RegisteredIntegrator):
    dissipates_energy=True

    def _rows(self,count):return range(count) if self.particles is None else self.particles

    def validate_rows(self,count):
        if not 1<=count<=self.max_atoms:raise ValueError('Verlet owner count exceeds max_atoms')
        if self.particles is not None and any(i>=count for i in self.particles):raise ValueError('Verlet selection contains missing owner rows')
        if self._expected_owners is not None and self._expected_owners!=count:raise ValueError('Verlet saved owner count does not match physical owners')

    def to_dict(self):
        settings=dict(style='displacement_limited' if self._limited else 'force_free',particles=None if self.particles is None else list(self.particles),max_atoms=self.max_atoms)
        if self._limited:settings['max_displacement']=self.max_displacement
        return settings

    def prepare_phase(self,context,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('Verlet integration phase requires JSON') from exc
        _phase(state,self);count=len(context.positions);self.validate_rows(count)
        if state['owners']:
            if state['owners']!=count:raise ValueError('Verlet phase does not match physical owners')
            return encoded
        return _encode_state(dict(state,owners=count))

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('Verlet integration phase requires JSON') from exc
        if verlet_from_phase(self.name,state) is None:raise ValueError('Verlet integration phase has a different algorithm')
        state['parameters']=self.to_dict();_phase(state,self);return _encode_state(state)


@dataclass(frozen=True,init=False)
class ForceFreeIntegrator(_Verlet):
    name: str = field(init=False,default=_FREE)
    initial_state: object = field(init=False,repr=False)
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    particles: tuple
    max_atoms: int
    _expected_owners: object = field(init=False,repr=False,compare=False,default=None)
    _limited=False

    def __init__(self,*,particles=None,max_atoms=1000000):_install(self,particles,max_atoms)


@dataclass(frozen=True,init=False)
class DisplacementLimitedIntegrator(_Verlet):
    name: str = field(init=False,default=_LIMIT)
    initial_state: object = field(init=False,repr=False)
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    max_displacement: float
    particles: tuple
    max_atoms: int
    _expected_owners: object = field(init=False,repr=False,compare=False,default=None)
    _limited=True

    def __init__(self,max_displacement,*,particles=None,max_atoms=1000000):
        _number(max_displacement,'maximum displacement',nonnegative=True);object.__setattr__(self,'max_displacement',float(max_displacement));_install(self,particles,max_atoms)


def verlet_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style') not in ('force_free','displacement_limited'):raise ValueError('expected force-free or displacement-limited integrator settings')
    factory=ForceFreeIntegrator if spec['style']=='force_free' else DisplacementLimitedIntegrator
    try:return factory(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing Verlet integrator settings') from exc


def verlet_from_phase(name,state):
    if name not in (_FREE,_LIMIT):return None
    if not isinstance(state,dict):raise ValueError('Verlet integration phase requires an object')
    model=verlet_from_spec(state.get('parameters'))
    if model.name!=name:raise ValueError('Verlet phase has a different algorithm')
    _phase(state,model);object.__setattr__(model,'_expected_owners',state['owners'] or None);return model


def displacement_limit_events(frame):
    try:state=json.loads(frame.integrator_state)
    except (AttributeError,TypeError,ValueError) as exc:raise ValueError('limit events require a completed displacement-limited frame') from exc
    name=getattr(getattr(frame,'settings',None),'integrator_name',None);model=verlet_from_phase(name,state)
    if model is None or not model._limited or not state['owners']:raise ValueError('limit events require an initialized displacement-limited phase')
    model.validate_rows(len(frame.positions));return state['events']

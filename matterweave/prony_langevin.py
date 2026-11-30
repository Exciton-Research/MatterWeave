"""Prony-memory Langevin dynamics with explicit auxiliary force and random phase."""

from dataclasses import dataclass,field
from fractions import Fraction
from itertools import islice
import json
from random import Random

from .brownian import _NAME as _POINT_NAME,_phase as _random_phase,_sqrt_ratio
from .canonical_rescale import _decay
from .fast_forward_langevin import _finite
from .gyration_spring import _particles
from .integrators import CustomIntegrator,_encode_state
from .interactions import _number
from .registered_integrators import RegisteredIntegrator
from .structure import _positive_integer
from .temperature_rescale import TemperatureRescale


_NAME='matterweave.prony-langevin-v1'


def _root(value):
    try:return _sqrt_ratio(value)
    except ValueError as exc:raise ValueError('Prony noise amplitude exceeds finite range') from exc


def _auxiliary(value,owners,terms,limit):
    if owners*terms*3>limit:raise ValueError('Prony auxiliary state exceeds max_auxiliary_values')
    try:
        rows=tuple(islice(iter(value),owners+1))
        if len(rows)!=owners:raise ValueError('owner count')
        result=[]
        for row in rows:
            row=tuple(islice(iter(row),terms+1))
            if len(row)!=terms:raise ValueError('term count')
            entries=[]
            for entry in row:
                entry=tuple(islice(iter(entry),4))
                if len(entry)!=3:raise ValueError('Cartesian values')
                for v in entry:_number(v,'Prony auxiliary force')
                entries.append(tuple(map(float,entry)))
            result.append(tuple(entries))
    except (TypeError,ValueError) as exc:raise ValueError('Prony auxiliary state requires finite owner by term by three values') from exc
    return tuple(result)


def _rng(state,model,half=0):
    if not isinstance(state,dict) or set(state)!={'algorithm','parameters','rng','steps','half','owners','auxiliary'} or state.get('algorithm')!=_NAME or type(state.get('half')) is not int or state['half']!=half or type(state.get('owners')) is not int or not 0<=state['owners']<=model.max_atoms:raise ValueError('Prony integration phase has an invalid algorithm, owners or half step')
    if state['auxiliary'] is None:
        if state['owners'] or state['steps'] or half:raise ValueError('Prony uninitialized phase requires initial progress')
    else:
        if not state['owners']:raise ValueError('Prony initialized phase requires owner rows')
        _auxiliary(state['auxiliary'],state['owners'],len(model.terms),model.max_auxiliary_values)
    return _random_phase(dict(algorithm=_POINT_NAME,parameters=state['parameters'],rng=state['rng'],steps=state['steps']),model.to_dict())


@dataclass(frozen=True,init=False)
class PronyLangevinIntegrator(RegisteredIntegrator):
    name: str = field(init=False,default=_NAME)
    initial_state: object = field(init=False,repr=False)
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    temperature: object
    terms: tuple
    seed: int
    frozen: bool
    zero: bool
    distribution: str
    particles: tuple
    initial_auxiliary: object
    final_temperature: object
    ramp_steps: object
    start_step: int
    step_offset: int
    parameters: tuple
    max_atoms: int
    max_terms: int
    max_auxiliary_values: int
    _target: object = field(init=False,repr=False,compare=False)
    _expected_owners: object = field(init=False,repr=False,compare=False,default=None)
    _cache: object = field(init=False,repr=False,compare=False)
    dissipates_energy=True
    protocol_absolute_steps=True

    def __init__(self,temperature,terms,seed,*,frozen=False,zero=False,distribution='uniform',particles=None,initial_auxiliary=None,final_temperature=None,ramp_steps=None,start_step=0,step_offset=0,parameters=(),max_atoms=1000000,max_terms=16,max_auxiliary_values=1000000):
        limit=_positive_integer(max_atoms,'max_atoms');max_terms=_positive_integer(max_terms,'max_terms');max_values=_positive_integer(max_auxiliary_values,'max_auxiliary_values');seed=_positive_integer(seed,'Prony seed')
        if max_terms>16:raise ValueError('Prony max_terms cannot exceed sixteen')
        try:
            rows=tuple(islice(iter(terms),max_terms+1));values=[]
            if not 1<=len(rows)<=max_terms:raise ValueError('term count')
            for row in rows:
                row=tuple(islice(iter(row),3))
                if len(row)!=2:raise ValueError('weight and timescale')
                _number(row[0],'Prony weight',nonnegative=True);_number(row[1],'Prony timescale',positive=True);values.append(tuple(map(float,row)))
        except (TypeError,ValueError) as exc:raise ValueError('Prony terms require nonnegative weight and positive timescale pairs within max_terms') from exc
        if type(frozen) is not bool or type(zero) is not bool:raise ValueError('Prony frozen and zero must be booleans')
        if distribution not in ('uniform','gaussian'):raise ValueError('Prony distribution must be uniform or gaussian')
        if type(step_offset) is not int or step_offset<0:raise ValueError('Prony step_offset requires a nonnegative integer')
        control=TemperatureRescale(temperature,final_temperature=final_temperature,ramp_steps=ramp_steps,start_step=start_step,parameters=parameters,max_atoms=limit)
        if initial_auxiliary is not None:
            if frozen:raise ValueError('Prony explicit auxiliaries and frozen initialization are separate choices')
            try:raw=tuple(islice(iter(initial_auxiliary),limit+1))
            except TypeError as exc:raise ValueError('Prony initial_auxiliary requires owner rows') from exc
            if not 1<=len(raw)<=limit:raise ValueError('Prony initial auxiliary owner count exceeds max_atoms')
            initial_auxiliary=_auxiliary(raw,len(raw),len(values),max_values)
        for key in ('temperature','final_temperature','ramp_steps','start_step','parameters'):object.__setattr__(self,key,getattr(control,key))
        for key,value in dict(terms=tuple(values),seed=seed,frozen=frozen,zero=zero,distribution=distribution,particles=_particles(particles,limit),initial_auxiliary=initial_auxiliary,step_offset=step_offset,max_atoms=limit,max_terms=max_terms,max_auxiliary_values=max_values,_target=control,_expected_owners=None,_cache={}).items():object.__setattr__(self,key,value)
        phase=dict(algorithm=_NAME,parameters=self.to_dict(),rng=Random(seed).getstate(),steps=0,half=0,owners=0,auxiliary=None)
        def initial(context,state):
            import numpy as np
            rng=_rng(state,self);self.validate_rows(len(context.positions));position=np.array(context.positions,dtype=float,copy=True);velocity=self._kick(context.velocities,context.forces,context.masses,context.dt,state);duration=Fraction(float(context.dt))
            for i in self._rows(len(position)):position[i]=tuple(_finite(Fraction(float(x))+duration*Fraction(float(v)),'Prony coordinate') for x,v in zip(position[i],velocity[i]))
            state=self._update(velocity,context.dt,context.step,rng,state)
            return position,velocity,dict(state,rng=rng.getstate(),half=1)
        def final(context,state):
            _rng(state,self,half=1);velocity=self._kick(context.velocities,context.forces,context.masses,context.dt,state);return velocity,dict(state,half=0,steps=state['steps']+1)
        CustomIntegrator.__init__(self,_NAME,initial,final,phase)

    def _rows(self,count):return range(count) if self.particles is None else self.particles

    def validate_rows(self,count):
        if not 1<=count<=self.max_atoms or count*len(self.terms)*3>self.max_auxiliary_values:raise ValueError('Prony owner or auxiliary count exceeds its bounds')
        if self.particles is not None and any(i>=count for i in self.particles):raise ValueError('Prony selection contains missing owner rows')
        if self.initial_auxiliary is not None and len(self.initial_auxiliary)!=count:raise ValueError('Prony initial auxiliary rows do not match owners')
        if self._expected_owners is not None and self._expected_owners!=count:raise ValueError('Prony saved auxiliary owner count does not match physical owners')

    def to_dict(self):
        return json.loads(json.dumps(dict(style='prony_langevin',temperature=self.temperature,terms=self.terms,seed=self.seed,frozen=self.frozen,zero=self.zero,distribution=self.distribution,particles=self.particles,initial_auxiliary=self.initial_auxiliary,final_temperature=self.final_temperature,ramp_steps=self.ramp_steps,start_step=self.start_step,step_offset=self.step_offset,parameters=self.parameters,max_atoms=self.max_atoms,max_terms=self.max_terms,max_auxiliary_values=self.max_auxiliary_values)))

    def _draw(self,rng):return rng.random()-.5 if self.distribution=='uniform' else rng.gauss(0.,1.)

    def prepare_phase(self,context,encoded):
        import numpy as np
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('Prony phase requires JSON') from exc
        rng=_rng(state,self);count=len(context.positions);self.validate_rows(count)
        if state['auxiliary'] is not None:
            if state['owners']!=count:raise ValueError('Prony auxiliary phase does not match physical owners')
            return encoded
        auxiliary=np.zeros((count,len(self.terms),3));selected=tuple(self._rows(count))
        if self.initial_auxiliary is not None:auxiliary[:]=np.asarray(self.initial_auxiliary,dtype=float)
        elif selected:
            target=self._target.target(context.step+self.step_offset) if not self.frozen and any(c for c,tau in self.terms) else 0.;factor=12 if self.distribution=='uniform' else 1
            for i in selected:
                for k,(c,tau) in enumerate(self.terms):
                    amplitude=Fraction(0) if self.frozen else Fraction(_root(Fraction(factor)*Fraction(target)*Fraction(c)/Fraction(tau)));draws=[Fraction(self._draw(rng)) for _ in range(3)];auxiliary[i,k]=tuple(_finite(amplitude*g,'Prony initial auxiliary force') for g in draws)
        return _encode_state(dict(state,owners=count,auxiliary=auxiliary.tolist(),rng=rng.getstate()))

    def _kick(self,velocities,forces,masses,dt,state):
        import numpy as np
        result=np.array(velocities,dtype=float,copy=True);half=Fraction(float(dt))/2
        if state['auxiliary'] is None or state['owners']!=len(result):raise ValueError('Prony integration requires initialized matching auxiliary rows')
        for i in self._rows(len(result)):
            mass=Fraction(float(masses[i,0]));result[i]=tuple(_finite(Fraction(float(v))+half*(Fraction(float(forces[i,axis]))+sum((Fraction(float(row[axis])) for row in state['auxiliary'][i]),Fraction(0)))/mass,'Prony kick velocity') for axis,v in enumerate(velocities[i]))
        return result

    def _update(self,velocity,dt,step,rng,state):
        selected=tuple(self._rows(len(velocity)))
        if not selected:return state
        duration=Fraction(float(dt))
        if float(dt) not in self._cache:
            if len(self._cache)>=4:self._cache.pop(next(iter(self._cache)))
            self._cache[float(dt)]=tuple(_decay(duration/Fraction(tau))[0] for c,tau in self.terms)
        theta=self._cache[float(dt)];single_zero=self.zero and len(selected)*len(self.terms)==1;target=self._target.target(step-1+self.step_offset) if not single_zero and any(c for c,tau in self.terms) else 0.;factor=24 if self.distribution=='uniform' else 2;noises={};total=[Fraction(0)]*3
        for i in selected:
            for k,(c,tau) in enumerate(self.terms):
                amplitude=Fraction(0) if single_zero else Fraction(_root(Fraction(factor)*Fraction(target)*Fraction(c)*(1-theta[k])**2/duration));noise=tuple(amplitude*Fraction(self._draw(rng)) for _ in range(3));noises[i,k]=noise;total=[a+b for a,b in zip(total,noise)]
        mean=tuple(v/(len(selected)*len(self.terms)) for v in total) if self.zero else (Fraction(0),)*3;auxiliary=[[list(row) for row in owner] for owner in state['auxiliary']]
        for i in selected:
            for k,(c,tau) in enumerate(self.terms):auxiliary[i][k]=[_finite(theta[k]*Fraction(float(old))-(1-theta[k])*Fraction(c)*Fraction(float(v))+noise-bias,'Prony auxiliary force') for old,v,noise,bias in zip(auxiliary[i][k],velocity[i],noises[i,k],mean)]
        return dict(state,auxiliary=auxiliary)

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('Prony phase requires JSON') from exc
        previous=prony_from_phase(_NAME,state)
        if previous.seed!=self.seed:return self._initial_json
        if len(previous.terms)!=len(self.terms):raise ValueError('Prony term-count changes require a new seed')
        state['parameters']=self.to_dict();_rng(state,self);return _encode_state(state)


def prony_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style')!='prony_langevin':raise ValueError('expected Prony Langevin integrator settings')
    try:return PronyLangevinIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing Prony Langevin settings') from exc


def prony_from_phase(name,state):
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('Prony phase requires an object')
    model=prony_from_spec(state.get('parameters'));_rng(state,model);object.__setattr__(model,'_expected_owners',state['owners'] or None);return model


def _frame_phase(frame):
    try:state=json.loads(frame.integrator_state)
    except (AttributeError,TypeError,ValueError) as exc:raise ValueError('Prony diagnostics require a completed Prony frame') from exc
    model=prony_from_phase(getattr(getattr(frame,'settings',None),'integrator_name',None),state)
    if model is None or state['auxiliary'] is None:raise ValueError('Prony diagnostics require an initialized phase')
    model.validate_rows(len(frame.positions));return model,state


def prony_auxiliary(frame):
    model,state=_frame_phase(frame)
    import numpy as np
    result=np.asarray(state['auxiliary'],dtype=float).copy();result.flags.writeable=False;return result


def prony_force(frame):
    model,state=_frame_phase(frame)
    import numpy as np
    result=np.asarray([[_finite(sum((Fraction(float(term[axis])) for term in owner),Fraction(0)),'Prony total auxiliary force') for axis in range(3)] for owner in state['auxiliary']],dtype=float);result.flags.writeable=False;return result

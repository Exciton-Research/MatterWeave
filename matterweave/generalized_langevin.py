"""Matrix GLE point dynamics with explicit auxiliary momenta and exact restart."""

from dataclasses import dataclass,field
from fractions import Fraction
from itertools import islice
import json
from random import Random

from .brownian import _NAME as _POINT_NAME,_phase
from .fast_forward_langevin import _finite
from .gle_matrices import arrays,matrix,operators,psd_root,diffusion_check,read_gle_matrix
from .gyration_spring import _particles
from .integrators import CustomIntegrator,_encode_state
from .interactions import _number
from .registered_integrators import RegisteredIntegrator
from .structure import _positive_integer
from .temperature_rescale import TemperatureRescale


_NAME='matterweave.gle-v1'


def _auxiliary(value,owners,dimension,limit):
    if owners*3*dimension>limit:raise ValueError('GLE auxiliary state exceeds max_auxiliary_values')
    try:
        rows=tuple(islice(iter(value),owners+1))
        if len(rows)!=owners:raise ValueError('owner count')
        result=[]
        for row in rows:
            row=tuple(islice(iter(row),4))
            if len(row)!=3:raise ValueError('three Cartesian rows')
            axes=[]
            for component in row:
                component=tuple(islice(iter(component),dimension+1))
                if len(component)!=dimension:raise ValueError('auxiliary dimension')
                for v in component:_number(v,'GLE auxiliary momentum')
                axes.append(tuple(map(float,component)))
            result.append(tuple(axes))
    except (TypeError,ValueError) as exc:raise ValueError('GLE auxiliary state requires owner by three by auxiliary-dimension finite values: '+str(exc)) from exc
    return tuple(result)


def _rng(state,model,half=0):
    if not isinstance(state,dict) or set(state)!={'algorithm','parameters','rng','steps','heat','half','remaining','owners','auxiliary'} or state.get('algorithm')!=_NAME or type(state.get('half')) is not int or state['half']!=half:raise ValueError('GLE integration phase has an invalid algorithm or half step')
    _number(state['heat'],'GLE thermostat heat')
    if type(state['remaining']) is not int or not 0<=state['remaining']<model.every or type(state['owners']) is not int or not 0<=state['owners']<=model.max_atoms:raise ValueError('GLE integration phase has invalid cadence or owners')
    if state['auxiliary'] is None:
        if state['owners'] or state['steps'] or state['heat'] or state['remaining'] or half:raise ValueError('GLE uninitialized auxiliary phase must be an initial state')
    else:
        if not state['owners']:raise ValueError('GLE initialized phase requires owner rows')
        if model.dimension==1:
            if state['auxiliary']!=[]:raise ValueError('GLE scalar phase has no auxiliary values')
        else:_auxiliary(state['auxiliary'],state['owners'],model.dimension-1,model.max_auxiliary_values)
    return _phase(dict(algorithm=_POINT_NAME,parameters=state['parameters'],rng=state['rng'],steps=state['steps']),model.to_dict())


@dataclass(frozen=True,init=False)
class GeneralizedLangevinIntegrator(RegisteredIntegrator):
    name: str = field(init=False,default=_NAME)
    initial_state: object = field(init=False,repr=False)
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    drift: tuple
    temperature: object
    seed: int
    covariance: object
    every: int
    particles: tuple
    initial_auxiliary: object
    final_temperature: object
    ramp_steps: object
    start_step: int
    step_offset: int
    parameters: tuple
    max_atoms: int
    max_dimension: int
    max_auxiliary_values: int
    _target: object = field(init=False,repr=False,compare=False)
    _base_covariance: object = field(init=False,repr=False,compare=False)
    _covariance_scale: float = field(init=False,repr=False,compare=False)
    _cache: object = field(init=False,repr=False,compare=False)
    _expected_owners: object = field(init=False,repr=False,compare=False,default=None)
    dissipates_energy=True
    protocol_absolute_steps=True

    def __init__(self,drift,temperature,seed,*,covariance=None,every=1,particles=None,initial_auxiliary=None,final_temperature=None,ramp_steps=None,start_step=0,step_offset=0,parameters=(),max_atoms=1000000,max_dimension=16,max_auxiliary_values=1000000):
        np=arrays();max_dimension=_positive_integer(max_dimension,'max_dimension');limit=_positive_integer(max_atoms,'max_atoms');max_values=_positive_integer(max_auxiliary_values,'max_auxiliary_values');every=_positive_integer(every,'GLE stride');seed=_positive_integer(seed,'GLE seed')
        if max_dimension>16:raise ValueError('GLE max_dimension cannot exceed sixteen')
        if type(step_offset) is not int or step_offset<0:raise ValueError('GLE step_offset requires a nonnegative integer')
        drift=matrix(drift,'drift',max_dimension);n=len(drift);covariance=None if covariance is None else matrix(covariance,'covariance',max_dimension)
        if covariance is not None and len(covariance)!=n:raise ValueError('GLE drift and covariance dimensions must match')
        base=np.eye(n) if covariance is None else np.asarray(covariance,dtype=float);scale=float(np.max(abs(base)));normalized=base/scale if scale else base;diffusion_check(drift,normalized)
        control=TemperatureRescale(temperature,final_temperature=final_temperature,ramp_steps=ramp_steps,start_step=start_step,parameters=parameters,max_atoms=limit)
        if covariance is not None and (isinstance(temperature,str) or final_temperature is not None):raise ValueError('GLE fixed covariance does not use target expressions or ramps')
        if initial_auxiliary is not None:
            if n==1:raise ValueError('GLE scalar integration has no initial auxiliary values')
            try:raw=tuple(islice(iter(initial_auxiliary),limit+1))
            except TypeError as exc:raise ValueError('GLE initial_auxiliary requires owner rows') from exc
            if not 1<=len(raw)<=limit:raise ValueError('GLE initial auxiliary owner count exceeds max_atoms')
            initial_auxiliary=_auxiliary(raw,len(raw),n-1,max_values)
        for key in ('temperature','final_temperature','ramp_steps','start_step','parameters'):object.__setattr__(self,key,getattr(control,key))
        for key,value in dict(drift=drift,seed=seed,covariance=covariance,every=every,particles=_particles(particles,limit),initial_auxiliary=initial_auxiliary,step_offset=step_offset,max_atoms=limit,max_dimension=max_dimension,max_auxiliary_values=max_values,_target=control,_base_covariance=normalized,_covariance_scale=scale,_cache={},_expected_owners=None).items():object.__setattr__(self,key,value)
        normalized.flags.writeable=False;phase=dict(algorithm=_NAME,parameters=self.to_dict(),rng=Random(seed).getstate(),steps=0,heat=0.,half=0,remaining=0,owners=0,auxiliary=None)
        def initial(context,state):
            rng=_rng(state,self);self.validate_rows(len(context.positions));position=np.array(context.positions,dtype=float,copy=True);velocity=np.array(context.velocities,dtype=float,copy=True)
            if not state['remaining']:velocity=self._bath(velocity,context.masses,context.dt,context.step,rng,state)
            half=Fraction(float(context.dt))/2
            for i in self._rows(len(position)):
                mass=Fraction(float(context.masses[i,0]));velocity[i]=tuple(_finite(Fraction(float(v))+half*Fraction(float(force))/mass,'GLE kick velocity') for v,force in zip(velocity[i],context.forces[i]));position[i]=tuple(_finite(Fraction(float(x))+2*half*Fraction(float(v)),'GLE coordinate') for x,v in zip(position[i],velocity[i]))
            return position,velocity,dict(state,rng=rng.getstate(),half=1)
        def final(context,state):
            rng=_rng(state,self,half=1);velocity=np.array(context.velocities,dtype=float,copy=True);half=Fraction(float(context.dt))/2
            for i in self._rows(len(velocity)):
                mass=Fraction(float(context.masses[i,0]));velocity[i]=tuple(_finite(Fraction(float(v))+half*Fraction(float(force))/mass,'GLE kick velocity') for v,force in zip(velocity[i],context.forces[i]))
            if not state['remaining']:velocity=self._bath(velocity,context.masses,context.dt,context.step,rng,state);remaining=self.every-1
            else:remaining=state['remaining']-1
            return velocity,dict(state,rng=rng.getstate(),half=0,steps=state['steps']+1,remaining=remaining)
        CustomIntegrator.__init__(self,_NAME,initial,final,phase)

    @property
    def dimension(self):return len(self.drift)

    def _rows(self,count):return range(count) if self.particles is None else self.particles

    def validate_rows(self,count):
        if not 1<=count<=self.max_atoms or count*3*(self.dimension-1)>self.max_auxiliary_values:raise ValueError('GLE owner or auxiliary count exceeds its bounds')
        if self.particles is not None and any(i>=count for i in self.particles):raise ValueError('GLE selection contains missing owner rows')
        if self.initial_auxiliary is not None and len(self.initial_auxiliary)!=count:raise ValueError('GLE initial auxiliary rows do not match owners')
        if self._expected_owners is not None and self._expected_owners!=count:raise ValueError('GLE saved auxiliary owner count does not match physical owners')

    def to_dict(self):
        return json.loads(json.dumps(dict(style='gle',drift=self.drift,temperature=self.temperature,seed=self.seed,covariance=self.covariance,every=self.every,particles=self.particles,initial_auxiliary=self.initial_auxiliary,final_temperature=self.final_temperature,ramp_steps=self.ramp_steps,start_step=self.start_step,step_offset=self.step_offset,parameters=self.parameters,max_atoms=self.max_atoms,max_dimension=self.max_dimension,max_auxiliary_values=self.max_auxiliary_values)))

    def prepare_phase(self,context,encoded):
        np=arrays()
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('GLE phase requires JSON') from exc
        rng=_rng(state,self);count=len(context.positions);self.validate_rows(count)
        if state['auxiliary'] is not None:
            if state['owners']!=count:raise ValueError('GLE auxiliary phase does not match physical owners')
            return encoded
        auxiliary=np.zeros((count,3,self.dimension-1));chosen=tuple(self._rows(count))
        if self.initial_auxiliary is not None:auxiliary[:]=np.asarray(self.initial_auxiliary,dtype=float)
        elif chosen and self.dimension>1:
            temperature=self._target.target(context.step+self.step_offset) if self.covariance is None else None;scale=temperature if self.covariance is None else self._covariance_scale;root=psd_root(self._base_covariance[1:,1:],'initial auxiliary covariance');root=root*float(scale**.5);draw=np.fromiter((rng.gauss(0.,1.) for _ in range(len(chosen)*3*(self.dimension-1))),dtype=float).reshape(len(chosen),3,self.dimension-1);auxiliary[list(chosen)]=draw@root.T
        if not np.isfinite(auxiliary).all():raise ValueError('GLE initial auxiliary momenta exceed finite range')
        return _encode_state(dict(state,owners=count,auxiliary=auxiliary.tolist() if self.dimension>1 else [],rng=rng.getstate()))

    def _operators(self,dt,temperature):
        key=float(dt),temperature
        if key in self._cache:return self._cache[key]
        evolution,root=operators(self.drift,self._base_covariance,Fraction(float(dt))*self.every/2);scale=temperature if self.covariance is None else self._covariance_scale;root=root*float(scale**.5);evolution.flags.writeable=False;root.flags.writeable=False
        if len(self._cache)>=4:self._cache.pop(next(iter(self._cache)))
        self._cache[key]=evolution,root;return evolution,root

    def _bath(self,velocities,masses,dt,step,rng,state):
        np=arrays();chosen=tuple(self._rows(len(velocities)));result=np.array(velocities,dtype=float,copy=True)
        if not chosen:return result
        if state['owners']!=len(velocities):raise ValueError('GLE auxiliary owner count does not match physical owners')
        temperature=self._target.target(step-1+self.step_offset) if self.covariance is None else None;evolution,root=self._operators(dt,temperature);index=list(chosen);mass=np.asarray(masses)[index,0];roots=np.sqrt(mass);auxiliary=np.asarray(state['auxiliary'],dtype=float) if self.dimension>1 else np.zeros((len(velocities),3,0));packed=np.empty((len(chosen),3,self.dimension));packed[:,:,0]=velocities[index]*roots[:,None];packed[:,:,1:]=auxiliary[index];draw=np.fromiter((rng.gauss(0.,1.) for _ in range(packed.size)),dtype=float).reshape(packed.shape)
        if np.array_equal(evolution,np.eye(self.dimension)) and not np.any(root):return result
        with np.errstate(over='ignore',invalid='ignore',divide='ignore'):updated=packed@evolution.T+draw@root.T;result[index]=updated[:,:,0]/roots[:,None]
        if not np.isfinite(updated).all() or not np.isfinite(result).all():raise ValueError('GLE bath output exceeds finite range')
        auxiliary[index]=updated[:,:,1:];delta=Fraction(0)
        for i in chosen:delta+=Fraction(float(masses[i,0]))*sum((Fraction(float(a))**2-Fraction(float(b))**2 for a,b in zip(velocities[i],result[i])),Fraction(0))/2
        state['auxiliary']=auxiliary.tolist() if self.dimension>1 else [];state['heat']=_finite(Fraction(float(state['heat']))+delta,'GLE thermostat heat');return result

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('GLE integration phase requires JSON') from exc
        previous=gle_from_phase(_NAME,state)
        if previous.seed!=self.seed:return self._initial_json
        if previous.dimension!=self.dimension:raise ValueError('GLE auxiliary dimension changes require a new seed')
        state['parameters']=self.to_dict();state['remaining']=min(state['remaining'],self.every-1);_rng(state,self);return _encode_state(state)


def gle_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style')!='gle':raise ValueError('expected GLE integrator settings')
    try:return GeneralizedLangevinIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing GLE settings') from exc


def gle_from_phase(name,state):
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('GLE phase requires an object')
    model=gle_from_spec(state.get('parameters'));_rng(state,model);object.__setattr__(model,'_expected_owners',state['owners'] or None);return model


def _frame_phase(frame):
    try:state=json.loads(frame.integrator_state)
    except (AttributeError,TypeError,ValueError) as exc:raise ValueError('GLE diagnostics require a completed GLE frame') from exc
    name=getattr(getattr(frame,'settings',None),'integrator_name',None);model=gle_from_phase(name,state)
    if model is None or state['auxiliary'] is None:raise ValueError('GLE diagnostics require an initialized GLE frame')
    model.validate_rows(len(frame.positions));return model,state


def gle_heat(frame):return _frame_phase(frame)[1]['heat']


def gle_auxiliary(frame):
    np=arrays();model,state=_frame_phase(frame);result=np.asarray(state['auxiliary'],dtype=float).copy() if model.dimension>1 else np.zeros((state['owners'],3,0));result.flags.writeable=False;return result

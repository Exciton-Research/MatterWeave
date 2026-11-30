"""Gronbech-Jensen point dynamics with explicit full/half velocity phase."""

from dataclasses import dataclass,field
from fractions import Fraction
from itertools import islice
import json
from math import log,log1p
from random import Random

from .fast_forward_langevin import _finite
from .brownian import _NAME as _POINT_NAME,_phase,_sqrt_ratio
from .canonical_rescale import _decay
from .gyration_spring import _particles
from .integrators import CustomIntegrator,_encode_state
from .interactions import _number
from .registered_integrators import RegisteredIntegrator
from .structure import _positive_integer
from .temperature_rescale import TemperatureRescale


_NAME='matterweave.gjf-v1'


def _root(value):
    try:return _sqrt_ratio(value)
    except ValueError as exc:raise ValueError('GJF coefficient exceeds finite range') from exc


def gjf_timestep(damping_time,c2):
    _number(damping_time,'GJF damping time',positive=True);_number(c2,'GJF method-seven c2')
    if not 0<c2<1:raise ValueError('GJF method-seven c2 must be strictly between zero and one')
    a=Fraction(float(c2));logarithm=Fraction(log1p(-float(1-a))) if a>Fraction(1,2) else Fraction(log(float(a)))
    result=_finite(Fraction(float(damping_time))*(1+a)*logarithm*logarithm/(2*(1-a)),'GJF method-seven timestep')
    if not result:raise ValueError('GJF method-seven timestep is below finite precision')
    return result


def _coefficients(method,dt,tau,c2):
    r=Fraction(float(dt))/Fraction(float(tau))
    if method==1:a=(1-r/2)/(1+r/2);c=(1/(1+r/2))
    elif method==2:a,_unused=_decay(r);c=(1-a)/r
    elif method==3:a=1-r;c=Fraction(1)
    elif method==4:
        z=Fraction(_root(1/(1+4*r)));g=2*z/(1+z);a=1-r*g*g if r<1 else g;c=g*g if r<1 else (1-a)/r
    elif method==5:a=1/(1+r);c=a
    elif method==6:a=1/(1+r/2)**2;c=(1+r/4)*a
    elif method==7:
        expected=gjf_timestep(tau,c2)
        if abs(Fraction(float(dt))-Fraction(expected))>Fraction(expected)*Fraction(2**-47):raise ValueError('GJF method seven requires dt=gjf_timestep(damping_time,c2)')
        a=Fraction(float(c2));c=(1-a)/r
    else:
        z=Fraction(_root(1/(1+r*r)));g=z/(1+r*z);c=2*g/(1+g) if r<1 else (1-g)/r;a=1-r*c if r<1 else g
    b=(1+a)/2
    if b<=0 or c<=0:raise ValueError('GJF coefficients require positive c1 and c3; reduce dt/damping_time')
    return a,b,c


def _vectors(value,count,limit):
    if not 1<=count<=limit:raise ValueError('GJF saved owner count exceeds max_atoms')
    try:
        rows=tuple(islice(iter(value),count+1))
        if len(rows)!=count:raise ValueError('owner count')
        for row in rows:
            if not isinstance(row,(list,tuple)) or len(row)!=3:raise ValueError('Cartesian values')
            for v in row:_number(v,'GJF saved velocity')
    except (TypeError,ValueError) as exc:raise ValueError('GJF saved velocities require finite owner by three values') from exc
    return rows


def _rng(state,model,half=0):
    if not isinstance(state,dict) or set(state)!={'algorithm','parameters','rng','steps','half','owners','onsite','midpoint','uses_onsite'} or state.get('algorithm')!=_NAME or type(state.get('half')) is not int or state['half']!=half or type(state.get('owners')) is not int or type(state.get('uses_onsite')) is not bool:raise ValueError('GJF integration phase has an invalid algorithm, owners or half step')
    if state['onsite'] is None:
        if state['owners'] or state['steps'] or half or state['midpoint'] is not None or state['uses_onsite']:raise ValueError('GJF uninitialized phase requires initial progress')
    else:
        _vectors(state['onsite'],state['owners'],model.max_atoms)
        if half:_vectors(state['midpoint'],state['owners'],model.max_atoms)
        elif state['midpoint'] is not None:raise ValueError('GJF completed phase cannot contain an internal midpoint')
    return _phase(dict(algorithm=_POINT_NAME,parameters=state['parameters'],rng=state['rng'],steps=state['steps']),model.to_dict())


@dataclass(frozen=True,init=False)
class GJFIntegrator(RegisteredIntegrator):
    name: str = field(init=False,default=_NAME)
    initial_state: object = field(init=False,repr=False)
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    temperature: object
    damping_time: float
    seed: int
    method: int
    velocity: str
    c2: object
    particles: tuple
    final_temperature: object
    ramp_steps: object
    start_step: int
    step_offset: int
    parameters: tuple
    max_atoms: int
    _target: object = field(init=False,repr=False,compare=False)
    _expected_owners: object = field(init=False,repr=False,compare=False,default=None)
    dissipates_energy=True
    protocol_absolute_steps=True

    def __init__(self,temperature,damping_time,seed,*,method=1,velocity='vhalf',c2=None,particles=None,final_temperature=None,ramp_steps=None,start_step=0,step_offset=0,parameters=(),max_atoms=1000000):
        _number(damping_time,'GJF damping time',positive=True);seed=_positive_integer(seed,'GJF seed');limit=_positive_integer(max_atoms,'max_atoms');selected=_particles(particles,limit)
        if type(method) is not int or not 1<=method<=8:raise ValueError('GJF method must be an integer from one through eight')
        if velocity not in ('vhalf','vfull'):raise ValueError('GJF velocity must be vhalf or vfull')
        if (method==7)!=(c2 is not None):raise ValueError('GJF c2 is required only for method seven')
        if method==7:gjf_timestep(damping_time,c2);c2=float(c2)
        if type(step_offset) is not int or step_offset<0:raise ValueError('GJF step_offset requires a nonnegative integer')
        control=TemperatureRescale(temperature,final_temperature=final_temperature,ramp_steps=ramp_steps,start_step=start_step,parameters=parameters,max_atoms=limit)
        for key in ('temperature','final_temperature','ramp_steps','start_step','parameters'):object.__setattr__(self,key,getattr(control,key))
        for key,value in dict(damping_time=float(damping_time),seed=seed,method=method,velocity=velocity,c2=c2,particles=selected,step_offset=step_offset,max_atoms=limit,_target=control,_expected_owners=None).items():object.__setattr__(self,key,value)
        phase=dict(algorithm=_NAME,parameters=self.to_dict(),rng=Random(seed).getstate(),steps=0,half=0,owners=0,onsite=None,midpoint=None,uses_onsite=False)
        def initial(context,state):
            import numpy as np
            self.validate_rows(len(context.positions));rng=_rng(state,self);count=len(context.positions);selected=tuple(self._rows(count));position=np.array(context.positions,dtype=float,copy=True);velocity=np.array(context.velocities,dtype=float,copy=True)
            if state['uses_onsite']:velocity[list(selected)]=np.asarray(state['onsite'])[list(selected)]
            midpoint=velocity.copy()
            if selected:
                a,b,c=_coefficients(self.method,context.dt,self.damping_time,self.c2);sqrt_b=Fraction(_root(b));ratio=Fraction(_root(c/b));h=Fraction(float(context.dt));temperature=self._target.target(context.step+self.step_offset)
                for i in selected:
                    mass=Fraction(float(context.masses[i,0]));noise=Fraction(_root(c*h*Fraction(temperature)/(2*Fraction(self.damping_time)*mass)));kicked=tuple(_finite(Fraction(float(v))+ratio*h*Fraction(float(f))/(2*mass),'GJF kick velocity') for v,f in zip(velocity[i],context.forces[i]));position[i]=tuple(_finite(Fraction(float(x))+ratio*h*Fraction(v)/2,'GJF coordinate') for x,v in zip(position[i],kicked));gaussian=tuple(Fraction(rng.gauss(0.,1.)) for _ in range(3));mid=tuple(_finite(sqrt_b*Fraction(v)+noise*g,'GJF half velocity') for v,g in zip(kicked,gaussian));after=tuple(_finite(a*Fraction(v)+2*b*noise*g/sqrt_b,'GJF bath velocity') for v,g in zip(kicked,gaussian));midpoint[i]=mid;velocity[i]=after;position[i]=tuple(_finite(Fraction(float(x))+ratio*h*Fraction(v)/2,'GJF coordinate') for x,v in zip(position[i],after))
            return position,velocity,dict(state,owners=count,onsite=context.velocities.tolist(),midpoint=midpoint.tolist(),rng=rng.getstate(),half=1,uses_onsite=False)
        def final(context,state):
            import numpy as np
            _rng(state,self,half=1);velocity=np.array(context.velocities,dtype=float,copy=True);selected=tuple(self._rows(len(velocity)))
            if selected:
                a,b,c=_coefficients(self.method,context.dt,self.damping_time,self.c2);ratio=Fraction(_root(c/b));half=Fraction(float(context.dt))/2
                for i in selected:
                    mass=Fraction(float(context.masses[i,0]));velocity[i]=tuple(_finite(Fraction(float(v))+ratio*half*Fraction(float(f))/mass,'GJF kick velocity') for v,f in zip(velocity[i],context.forces[i]))
            onsite=velocity.tolist()
            if self.velocity=='vhalf':velocity[list(selected)]=np.asarray(state['midpoint'])[list(selected)]
            return velocity,dict(state,onsite=onsite,midpoint=None,half=0,steps=state['steps']+1,uses_onsite=self.velocity=='vhalf')
        CustomIntegrator.__init__(self,_NAME,initial,final,phase)

    def _rows(self,count):return range(count) if self.particles is None else self.particles

    def validate_rows(self,count):
        if not 1<=count<=self.max_atoms:raise ValueError('GJF owner count exceeds max_atoms')
        if self.particles is not None and any(i>=count for i in self.particles):raise ValueError('GJF selection contains missing owner rows')
        if self._expected_owners is not None and self._expected_owners!=count:raise ValueError('GJF saved owner count does not match physical owners')

    def to_dict(self):
        return dict(style='gjf',temperature=self.temperature,damping_time=self.damping_time,seed=self.seed,method=self.method,velocity=self.velocity,c2=self.c2,particles=None if self.particles is None else list(self.particles),final_temperature=self.final_temperature,ramp_steps=self.ramp_steps,start_step=self.start_step,step_offset=self.step_offset,parameters=[list(row) for row in self.parameters],max_atoms=self.max_atoms)

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('GJF integration phase requires JSON') from exc
        old=gjf_from_phase(_NAME,state)
        if old.seed!=self.seed:return self._initial_json
        state['parameters']=self.to_dict();_rng(state,self);return _encode_state(state)


def gjf_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style')!='gjf':raise ValueError('expected GJF integrator settings')
    try:return GJFIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing GJF settings') from exc


def gjf_from_phase(name,state):
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('GJF phase requires an object')
    model=gjf_from_spec(state.get('parameters'));_rng(state,model);object.__setattr__(model,'_expected_owners',state['owners'] or None);return model


def gjf_onsite(frame):
    try:state=json.loads(frame.integrator_state)
    except (AttributeError,TypeError,ValueError) as exc:raise ValueError('GJF velocities require a completed GJF frame') from exc
    model=gjf_from_phase(getattr(getattr(frame,'settings',None),'integrator_name',None),state)
    if model is None:raise ValueError('GJF velocities require its registered phase')
    import numpy as np
    model.validate_rows(len(frame.positions));result=np.array(frame.velocities,dtype=float,copy=True)
    if state['uses_onsite']:
        selected=list(model._rows(len(result)));result[selected]=np.asarray(state['onsite'])[selected]
    result.flags.writeable=False;return result

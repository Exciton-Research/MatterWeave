"""Gaussian isokinetic point integration with a captured kinetic energy shell."""

from dataclasses import dataclass,field
from fractions import Fraction
import json

from .brownian import _sqrt_ratio
from .canonical_rescale import _decay
from .fast_forward_langevin import _finite
from .integrators import CustomIntegrator,_encode_state
from .registered_integrators import RegisteredIntegrator
from .structure import _positive_integer


_NAME='matterweave.isokinetic-v1'


def _energy(velocities,masses):
    return sum((Fraction(float(masses[i,0]))*sum((Fraction(float(v))**2 for v in row),Fraction(0))/2 for i,row in enumerate(velocities)),Fraction(0))


def _root(value):
    try:return _sqrt_ratio(value)
    except ValueError as exc:raise ValueError('isokinetic coefficient exceeds finite range') from exc


def _phase(state,model,half=0):
    if not isinstance(state,dict) or set(state)!={'algorithm','parameters','steps','half','owners','target'} or state.get('algorithm')!=_NAME or state.get('parameters')!=model.to_dict() or type(state.get('half')) is not int or state['half']!=half or type(state.get('steps')) is not int or state['steps']<0 or type(state.get('owners')) is not int or not 0<=state['owners']<=model.max_atoms:raise ValueError('isokinetic integration phase has invalid settings or progress')
    if state['target'] is None:
        if state['owners'] or state['steps'] or half:raise ValueError('isokinetic uninitialized phase requires initial progress')
        return None
    values=state['target']
    if not state['owners'] or not isinstance(values,(list,tuple)) or len(values)!=2 or any(type(v) is not int or v<=0 or v.bit_length()>10000 for v in values):raise ValueError('isokinetic phase requires a positive captured kinetic energy')
    target=Fraction(*values)
    if not _finite(target,'isokinetic captured kinetic energy'):raise ValueError('isokinetic captured kinetic energy is below finite precision')
    return target


def _flow(velocities,forces,masses,half,target):
    import numpy as np
    result=np.array(velocities,dtype=float,copy=True);current=_energy(result,masses)
    if not current or abs(current-target)>target*Fraction(1,10**10):raise ValueError('isokinetic velocities no longer match the captured kinetic energy')
    a=sum((Fraction(float(f))*Fraction(float(v)) for row,speed in zip(forces,result) for f,v in zip(row,speed)),Fraction(0))/(2*current);b=sum((sum((Fraction(float(f))**2 for f in row),Fraction(0))/Fraction(float(masses[i,0])) for i,row in enumerate(forces)),Fraction(0))/(2*current)
    if not b or b==a*a:return result
    square=half*half*b
    if square<=Fraction(1,4):
        cosine=Fraction(1);sinc=Fraction(1);ct=Fraction(1);st=Fraction(1)
        for k in range(1,65):
            ct*=square/((2*k-1)*(2*k));st*=square/((2*k)*(2*k+1));cosine+=ct;sinc+=st
            if max(abs(ct),abs(st))<Fraction(1,2**100):break
        denominator=cosine+a*half*sinc;duration=half*(sinc+a*half*(cosine-1)/square)
        for i,row in enumerate(result):
            mass=Fraction(float(masses[i,0]));result[i]=tuple(_finite((Fraction(float(v))+duration*Fraction(float(f))/mass)/denominator,'isokinetic velocity') for v,f in zip(row,forces[i]))
    else:
        if square>700**2:raise ValueError('isokinetic forcing interval exceeds its supported range; reduce dt')
        z=Fraction(_root(square));carry,_unused=_decay(z);ratio=a*a/b;root=Fraction(_root(ratio));direction=(ratio+root)/(1+root);direction=direction if a>=0 else -direction;denominator=(1+direction)+(1-direction)*carry*carry;projection=((1+direction)-(1-direction)*carry*carry)/denominator;scale=2*carry/denominator;parallel=a/b
        for i,row in enumerate(result):
            mass=Fraction(float(masses[i,0]));result[i]=tuple(_finite(scale*(Fraction(float(v))-parallel*Fraction(float(f))/mass)+projection*half*Fraction(float(f))/(z*mass),'isokinetic velocity') for v,f in zip(row,forces[i]))
    after=_energy(result,masses)
    if not after:raise ValueError('isokinetic velocity shell is below finite precision')
    scale=Fraction(_root(target/after))
    for i,row in enumerate(result):result[i]=tuple(_finite(scale*Fraction(float(v)),'isokinetic velocity') for v in row)
    return result


@dataclass(frozen=True,init=False)
class IsokineticIntegrator(RegisteredIntegrator):
    name: str = field(init=False,default=_NAME)
    initial_state: object = field(init=False,repr=False)
    initial_integrate: object = field(init=False,repr=False,compare=False)
    final_integrate: object = field(init=False,repr=False,compare=False)
    max_atoms: int
    _expected_owners: object = field(init=False,repr=False,compare=False,default=None)
    dissipates_energy=True

    def __init__(self,*,max_atoms=1000000):
        object.__setattr__(self,'max_atoms',_positive_integer(max_atoms,'max_atoms'));object.__setattr__(self,'_expected_owners',None);phase=dict(algorithm=_NAME,parameters=self.to_dict(),steps=0,half=0,owners=0,target=None)
        def initial(context,state):
            import numpy as np
            target=_phase(state,self);self.validate_rows(len(context.positions))
            if target is None:raise ValueError('isokinetic integration requires its initialized kinetic shell')
            half=Fraction(float(context.dt))/2;velocity=_flow(context.velocities,context.forces,context.masses,half,target);position=np.array(context.positions,dtype=float,copy=True)
            for i,row in enumerate(position):position[i]=tuple(_finite(Fraction(float(x))+2*half*Fraction(float(v)),'isokinetic coordinate') for x,v in zip(row,velocity[i]))
            return position,velocity,dict(state,half=1)
        def final(context,state):
            target=_phase(state,self,half=1);velocity=_flow(context.velocities,context.forces,context.masses,Fraction(float(context.dt))/2,target);return velocity,dict(state,half=0,steps=state['steps']+1)
        CustomIntegrator.__init__(self,_NAME,initial,final,phase)

    def validate_rows(self,count):
        if not 1<=count<=self.max_atoms:raise ValueError('isokinetic owner count exceeds max_atoms')
        if self._expected_owners is not None and self._expected_owners!=count:raise ValueError('isokinetic saved owner count does not match physical owners')

    def to_dict(self):return dict(style='isokinetic',max_atoms=self.max_atoms)

    def prepare_phase(self,context,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('isokinetic phase requires JSON') from exc
        target=_phase(state,self);count=len(context.positions);self.validate_rows(count)
        if target is not None:
            if state['owners']!=count:raise ValueError('isokinetic captured shell does not match physical owners')
            return encoded
        target=_energy(context.velocities,context.masses)
        if target<=0 or not _finite(target,'isokinetic captured kinetic energy'):raise ValueError('isokinetic integration requires positive representable initial kinetic energy')
        return _encode_state(dict(state,owners=count,target=[target.numerator,target.denominator]))

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('isokinetic phase requires JSON') from exc
        isokinetic_from_phase(_NAME,state);state['parameters']=self.to_dict();_phase(state,self);return _encode_state(state)


def isokinetic_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style')!='isokinetic':raise ValueError('expected isokinetic integrator settings')
    try:return IsokineticIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported isokinetic integrator settings') from exc


def isokinetic_from_phase(name,state):
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('isokinetic phase requires an object')
    model=isokinetic_from_spec(state.get('parameters'));_phase(state,model);object.__setattr__(model,'_expected_owners',state['owners'] or None);return model


def isokinetic_target(frame):
    try:state=json.loads(frame.integrator_state)
    except (AttributeError,TypeError,ValueError) as exc:raise ValueError('isokinetic target requires a completed isokinetic frame') from exc
    model=isokinetic_from_phase(getattr(getattr(frame,'settings',None),'integrator_name',None),state)
    if model is None or state['target'] is None:raise ValueError('isokinetic target requires its initialized phase')
    model.validate_rows(len(frame.positions));return float(Fraction(*state['target']))

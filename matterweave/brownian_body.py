"""Body-frame Brownian mobility and normalized quaternion Euler motion."""

from dataclasses import dataclass,replace
from fractions import Fraction
from itertools import islice
import json
from math import hypot
from numbers import Real
from random import Random

from .brownian import BrownianIntegrator,_NAME as _POINT_NAME,_finite,_phase,_sqrt_ratio
from .gyration_spring import _particles
from .integrators import CustomIntegrator,_encode_state
from .interactions import _number
from .rotation import matrix
from .structure import _positive_integer


_NAME='matterweave.brownian-body-v1'


def _friction(value,label):
    try:values=(value,)*3 if isinstance(value,Real) else tuple(islice(iter(value),4))
    except TypeError as exc:raise ValueError(label+' requires a positive scalar or three positive components') from exc
    if len(values)!=3:raise ValueError(label+' requires three positive components')
    for item in values:_number(item,label,positive=True)
    return tuple(map(float,values))


def _axes(value,label):
    try:values=tuple(islice(iter(value),4))
    except TypeError as exc:raise ValueError(label+' requires three booleans') from exc
    if len(values)!=3 or any(type(v) is not bool for v in values):raise ValueError(label+' requires three booleans')
    return values


def _rng(state,parameters):
    if not isinstance(state,dict) or state.get('algorithm')!=_NAME:raise ValueError('Brownian body integration phase requires its registered algorithm')
    return _phase(dict(state,algorithm=_POINT_NAME),parameters)


def _unit_quaternion(values):
    scale=max(map(abs,values));norm=hypot(*(float(v/scale) for v in values))
    return tuple(float(v/scale/Fraction(norm)) for v in values)


@dataclass(frozen=True,init=False)
class BrownianBodyIntegrator(BrownianIntegrator):
    rotational_friction: tuple
    rotational_temperature: float
    rotation_axes: tuple
    integrates_bodies=True

    def __init__(self,temperature,friction,rotational_friction,seed,*,rotational_temperature=None,distribution='uniform',particles=None,axes=(True,True,True),rotation_axes=(True,True,True),max_atoms=1000000):
        _number(temperature,'Brownian body temperature',nonnegative=True);rotational_temperature=temperature if rotational_temperature is None else rotational_temperature;_number(rotational_temperature,'Brownian rotation temperature',nonnegative=True);seed=_positive_integer(seed,'Brownian seed');limit=_positive_integer(max_atoms,'max_atoms')
        if distribution not in ('uniform','gaussian','none'):raise ValueError('Brownian distribution must be uniform, gaussian or none')
        values=dict(temperature=float(temperature),friction=_friction(friction,'Brownian translation friction'),rotational_friction=_friction(rotational_friction,'Brownian rotation friction'),rotational_temperature=float(rotational_temperature),seed=seed,distribution=distribution,particles=_particles(particles,limit),axes=_axes(axes,'Brownian translation axes'),rotation_axes=_axes(rotation_axes,'Brownian rotation axes'),max_atoms=limit)
        for name,value in values.items():object.__setattr__(self,name,value)
        phase=dict(algorithm=_NAME,parameters=self.to_dict(),rng=Random(seed).getstate(),steps=0)
        def callback(context,state):raise ValueError('Brownian bodies require their native body integration path')
        CustomIntegrator.__init__(self,_NAME,callback,callback,phase)

    def to_dict(self):
        return dict(style='brownian_body',temperature=self.temperature,friction=list(self.friction),rotational_friction=list(self.rotational_friction),rotational_temperature=self.rotational_temperature,seed=self.seed,distribution=self.distribution,particles=None if self.particles is None else list(self.particles),axes=list(self.axes),rotation_axes=list(self.rotation_axes),max_atoms=self.max_atoms)

    def validate_state(self,state):
        self.validate_rows(len(state.ids))
        if type(state.step) is not int or state.step<0:raise ValueError('Brownian bodies require a nonnegative integer step')
        if state.semiaxes is None or state.radii is not None or state.contact_history:raise ValueError('Brownian bodies require semiaxes/quaternions without radius/contact state')

    def continue_state(self,encoded):
        try:state=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('Brownian body integration phase requires JSON') from exc
        previous=body_from_phase(_NAME,state)
        if previous.seed!=self.seed:return self._initial_json
        state['parameters']=self.to_dict();_rng(state,self.to_dict());return _encode_state(state)

    def _rng_for(self,state):return _rng(state,self.to_dict())

    def _mobility_rotation(self,state,index,finite):return matrix(state.quaternions[index]) if finite else ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))

    def _torque_active(self,axis):return self.rotation_axes[axis]

    def _rotate(self,quaternion,delta):
        if not any(delta):return quaternion
        w,x,y,z=map(Fraction,quaternion);a,b,c=delta;turn=(-x*a-y*b-z*c,w*a+y*c-z*b,w*b+z*a-x*c,w*c+x*b-y*a);return _unit_quaternion(tuple(old+increment/2 for old,increment in zip((w,x,y,z),turn)))

    def advance(self,state,result,dt,encoded):
        self.validate_state(state);_number(dt,'Brownian timestep',positive=True)
        try:phase=json.loads(encoded)
        except (TypeError,ValueError) as exc:raise ValueError('Brownian body integration phase requires JSON') from exc
        rng=self._rng_for(phase);torques=result.torques if result.torques is not None else ((0.,)*3,)*len(state.ids);selected=range(len(state.ids)) if self.particles is None else self.particles;dt=Fraction(float(dt));positions=list(state.positions);velocities=list(state.velocities);quaternions=list(state.quaternions);noisy=self.distribution!='none';factor=24 if self.distribution=='uniform' else 2
        trans_noise=tuple(_sqrt_ratio(Fraction(factor)*Fraction(self.temperature)/(dt*Fraction(gamma))) for gamma in self.friction) if noisy and selected and any(self.axes) else (0.,)*3
        rot_noise=tuple(_sqrt_ratio(Fraction(factor)*Fraction(self.rotational_temperature)*dt/Fraction(gamma)) if active else 0. for gamma,active in zip(self.rotational_friction,self.rotation_axes)) if noisy and selected and any(self.rotation_axes) and any(any(state.semiaxes[i]) for i in selected) else (0.,)*3
        def draw():return rng.random()-.5 if self.distribution=='uniform' else rng.gauss(0.,1.) if self.distribution=='gaussian' else 0.
        for i in selected:
            finite=any(state.semiaxes[i]);rotation=self._mobility_rotation(state,i,finite)
            if finite:
                delta=[]
                for axis,active in enumerate(self.rotation_axes):
                    torque_active=self._torque_active(axis)
                    if not active and not torque_active:delta.append(Fraction(0));continue
                    torque=sum((Fraction(rotation[k][axis])*Fraction(torques[i][k]) for k in range(3)),Fraction(0)) if torque_active else Fraction(0);delta.append(dt*torque/Fraction(self.rotational_friction[axis])+(Fraction(rot_noise[axis])*Fraction(draw()) if active else Fraction(0)))
                quaternions[i]=self._rotate(state.quaternions[i],delta)
            if any(self.axes):
                body_velocity=[]
                for axis in range(3):
                    force=sum((Fraction(rotation[k][axis])*Fraction(result.forces[i][k]) for k in range(3)),Fraction(0));body_velocity.append(force/Fraction(self.friction[axis])+Fraction(trans_noise[axis])*Fraction(draw()))
                world=tuple(sum((Fraction(rotation[k][axis])*body_velocity[axis] for axis in range(3)),Fraction(0)) if active else Fraction(0) for k,active in enumerate(self.axes));positions[i]=tuple(_finite(Fraction(old)+dt*v,'body coordinate') for old,v in zip(state.positions[i],world));velocities[i]=tuple(_finite(v,'body drift velocity') for v in world)
            else:velocities[i]=(0.,)*3
        return replace(state,positions=positions,velocities=velocities,quaternions=quaternions,step=state.step+1),_encode_state(dict(algorithm=self.name,parameters=self.to_dict(),rng=rng.getstate(),steps=phase['steps']+1))


def body_from_spec(spec):
    if not isinstance(spec,dict) or spec.get('style')!='brownian_body':raise ValueError('expected Brownian body integrator settings')
    try:return BrownianBodyIntegrator(**{key:value for key,value in spec.items() if key!='style'})
    except TypeError as exc:raise ValueError('unsupported or missing Brownian body settings') from exc


def body_from_phase(name,state):
    if name!=_NAME:return None
    if not isinstance(state,dict):raise ValueError('Brownian body integration phase requires an object')
    integrator=body_from_spec(state.get('parameters'));_rng(state,integrator.to_dict());return integrator


def body_frames(positions,velocities,box,*,integrator,masses,types,charges,semiaxes,quaternions,angular_momenta,charge_velocities,model,bonds,angles,dihedrals,potentials,dt,steps,start_step,workers,pressure,phase=None,restart_forces=None,restart_torques=None,restart_virial=None,restart_energy=None,restart_virial_lower=None):
    import numpy as np
    from math import isfinite
    from .array_md import Frame,RunSettings
    from .array_spheres import _readonly
    from .core import State,Cell,Evaluation,evaluate
    from .native import potential_spec
    from .pressure import pressure_tensor
    from .brownian import brownian_from_phase
    from .charge_dynamics import charge_propagator
    from .coordinate_steps import post_drift_state
    from .one_way import end_step_state

    if type(start_step) is not int or start_step<0 or type(workers) is not int or workers<1:raise ValueError('Brownian bodies require a nonnegative starting step and positive worker count')
    _number(dt,'Brownian timestep',positive=True)
    if type(steps) is not int or steps<0:raise ValueError('Brownian steps must be a nonnegative integer')
    for label,values in (('positions',positions),('velocities',velocities),('masses',masses),('semiaxes',semiaxes),('quaternions',quaternions),('angular momenta',angular_momenta),('charge velocities',charge_velocities)):
        if values is not None and np.asarray(values).dtype.kind not in 'fiu':raise ValueError('Brownian '+label+' requires numeric values')
    n=len(positions);mass=_readonly(masses)
    if mass.shape not in ((),(n,)):raise ValueError('Brownian masses require one scalar or one value per owner')
    raw_cell=box if isinstance(box,Cell) else Cell(box);cell=Cell(tuple(map(float,raw_cell.lengths)),tuple(map(float,raw_cell.tilts)),raw_cell.periodic)
    rows=lambda values:tuple(tuple(map(float,row)) for row in values)
    state=State(range(n),tuple(map(float,np.broadcast_to(mass,(n,)))),rows(positions),rows(velocities),cell,step=start_step,types=types,charges=charges,semiaxes=rows(semiaxes) if semiaxes is not None else None,quaternions=rows(quaternions) if quaternions is not None else None,angular_momenta=rows(angular_momenta) if angular_momenta is not None else ((0.,)*3,)*n,charge_velocities=charge_velocities);integrator.validate_state(state)
    phase=integrator._initial_json if phase is None else phase
    try:restored=brownian_from_phase(integrator.name,json.loads(phase))
    except (TypeError,ValueError) as exc:raise ValueError('invalid Brownian body integration phase: '+str(exc)) from exc
    if restored.to_dict()!=integrator.to_dict():raise ValueError('Brownian body integration phase does not match its settings')
    terms=tuple(p for p in (model,bonds,angles,dihedrals) if p is not None)+tuple(potentials)
    for term in terms:potential_spec(term)
    motion=charge_propagator(terms,state)
    if motion is not None:state=motion.initialize(state)
    settings=RunSettings(_readonly(cell.lengths),mass,None,None,dt,potentials=terms,cell=cell,integrator_name=integrator.name);labels=np.asarray(state.types,dtype=np.int64);labels.flags.writeable=False;axes=_readonly(state.semiaxes)
    cache=restart_forces,restart_torques,restart_virial,restart_energy
    if any(value is not None for value in cache):
        if any(value is None for value in cache):raise ValueError('Brownian body restart requires forces, torques, virial and energy together')
        result=Evaluation(float(restart_energy),tuple(map(tuple,restart_forces)),tuple(restart_virial),state.charges,tuple(map(tuple,restart_torques)),virial_lower=tuple(restart_virial_lower) if restart_virial_lower is not None else tuple(restart_virial)[3:])
        for label,values,width in (('force',result.forces,3),('torque',result.torques,3)):
            data=np.asarray(values)
            if data.shape!=(n,width) or data.dtype.kind not in 'fiu' or not np.isfinite(data).all():raise ValueError('Brownian body restart '+label+' is invalid')
        if len(result.virial)!=6 or len(result.virial_lower)!=3 or not all(isfinite(v) for v in (*result.virial,*result.virial_lower,result.energy)):raise ValueError('Brownian body restart energy or force moments are invalid')
    else:result=evaluate(state,terms,virial=True)
    if result.charges is not None:state=replace(state,charges=result.charges)
    for index in range(steps+1):
        if index:
            if motion is not None:state=motion.drift(motion.kick(state,dt/2),dt)
            state,phase=integrator.advance(state,result,dt,phase);state=post_drift_state(state,terms);result=evaluate(state,terms,virial=True)
            if result.charges is not None:state=replace(state,charges=result.charges)
            if motion is not None:state=motion.kick(state,dt/2,phase=1)
            state=end_step_state(state,terms,dt=dt)
        charge_kinetic=motion.kinetic_energy(state) if motion is not None else 0.
        if not all(isfinite(value) for value in (state.kinetic_energy,result.energy+state.kinetic_energy,charge_kinetic)):raise ValueError('Brownian body kinetic or total energy exceeds finite range')
        yield Frame(state.step,_readonly(state.positions),_readonly(state.velocities),_readonly(result.forces),result.energy,state.kinetic_energy,settings=settings,types=labels,pressure_tensor=pressure_tensor(state,result) if pressure else None,charges=_readonly(state.charges),semiaxes=axes,quaternions=_readonly(state.quaternions),angular_momenta=_readonly(state.angular_momenta),torques=_readonly(result.torques),rotational_kinetic_energy=state.rotational_kinetic_energy,integration_virial=result.virial,integration_virial_lower=result.virial_lower if result.virial_lower is not None else result.virial[3:],integrator_state=phase,charge_velocities=_readonly(state.charge_velocities) if state.charge_velocities is not None else None,charge_kinetic_energy=charge_kinetic)

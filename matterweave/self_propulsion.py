"""Active center forces along velocity, explicit dipoles or body directions."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import hypot,isfinite

from .core import Evaluation,particle_type
from .gyration_spring import _particles
from .heat_flux import _contract
from .interactions import _number
from .potentials import _VirialPotential
from .region_kinetics import region_particle_ids
from .regions import region_from_spec,region_spec
from .rotation import matrix
from .structure import _positive_integer


def _finite(value):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('self-propulsion force exceeds finite range') from exc
    if not isfinite(result):raise ValueError('self-propulsion force exceeds finite range')
    return result


def _vector(value,label):
    try:row=tuple(islice(iter(value),4))
    except TypeError as exc:raise ValueError(label+' requires three finite components') from exc
    if len(row)!=3:raise ValueError(label+' requires three finite components')
    for v in row:_number(v,label)
    return tuple(map(float,row))



@dataclass(frozen=True)
class SelfPropulsion(_VirialPotential):
    magnitude: float
    mode: str = 'velocity'
    particles: tuple = None
    direction: tuple = None
    dipoles: tuple = ()
    dipole_frame: str = 'world'
    speed_threshold: float = 1e-7
    virial_mode: str = 'auto'
    region: object = None
    max_atoms: int = 1000000
    step_offset: int = 0

    dynamics_only=True
    velocity_dependent=True
    protocol_absolute_steps=True

    def __post_init__(self):
        _number(self.magnitude,'self-propulsion magnitude');_number(self.speed_threshold,'self-propulsion speed threshold',nonnegative=True);limit=_positive_integer(self.max_atoms,'max_atoms')
        if self.mode not in ('velocity','dipole','quat'):raise ValueError('self-propulsion mode must be velocity, dipole or quat')
        if self.dipole_frame not in ('world','body') or self.dipole_frame=='body' and self.mode!='dipole':raise ValueError('self-propulsion dipole_frame body requires dipole mode')
        if self.direction is not None and self.mode!='quat':raise ValueError('self-propulsion direction requires quat mode')
        direction=_vector((1.,0.,0.) if self.direction is None else self.direction,'self-propulsion body direction') if self.mode=='quat' else None
        if direction is not None and not any(direction):raise ValueError('self-propulsion body direction must be nonzero')
        try:rows=tuple(islice(iter(self.dipoles),limit+1))
        except TypeError as exc:raise ValueError('self-propulsion dipoles require type,x,y,z rows') from exc
        if len(rows)>limit:raise ValueError('self-propulsion dipoles exceed max_atoms')
        moments=[]
        for row in rows:
            try:row=tuple(islice(iter(row),5))
            except TypeError as exc:raise ValueError('self-propulsion dipoles require type,x,y,z rows') from exc
            if len(row)!=4:raise ValueError('self-propulsion dipoles require type,x,y,z rows')
            moments.append((particle_type(row[0]),*_vector(row[1:],'self-propulsion dipole')))
        if len({row[0] for row in moments})!=len(moments):raise ValueError('self-propulsion dipole types must be distinct')
        if bool(moments)!=(self.mode=='dipole'):raise ValueError('self-propulsion dipole mode requires explicit moments; other modes do not accept them')
        if type(self.step_offset) is not int or self.step_offset<0:raise ValueError('self-propulsion step_offset must be a nonnegative integer')
        virial=('none' if self.mode=='velocity' else 'position') if self.virial_mode=='auto' else self.virial_mode
        if virial not in ('none','position'):raise ValueError('self-propulsion virial_mode must be auto, none or position')
        region=region_from_spec(self.region) if isinstance(self.region,dict) else self.region
        if region is not None:region_spec(region)
        object.__setattr__(self,'magnitude',float(self.magnitude));object.__setattr__(self,'speed_threshold',float(self.speed_threshold));object.__setattr__(self,'particles',_particles(self.particles,limit));object.__setattr__(self,'direction',direction);object.__setattr__(self,'dipoles',tuple(sorted(moments)));object.__setattr__(self,'virial_mode',virial);object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'region',region)

    def _owners(self,state):
        if len(state.ids)>self.max_atoms:raise ValueError('self-propulsion owner count exceeds max_atoms')
        selected=state.ids if self.particles is None else self.particles
        if not set(selected).issubset(state.ids):raise ValueError('self-propulsion selection contains missing owner IDs')
        if type(state.step) is not int or state.step<0:raise ValueError('self-propulsion requires a nonnegative integer step')
        if self.region is not None:selected=region_particle_ids(state,self.region,ids=selected,step=state.step+self.step_offset,max_atoms=self.max_atoms)
        selected=set(selected);indices=tuple(sorted((i for i,pid in enumerate(state.ids) if pid in selected),key=lambda i:state.ids[i]))
        if self.mode=='quat' or self.mode=='dipole' and self.dipole_frame=='body':
            if indices and (state.semiaxes is None or any(not any(state.semiaxes[i]) for i in indices)):raise ValueError('body self-propulsion requires finite ellipsoids; use equal semiaxes for spherical bodies')
        types={row[0] for row in self.dipoles}
        if self.mode=='dipole' and any(state.types[i] not in types for i in indices):raise ValueError('self-propulsion is missing a selected dipole type')
        return indices

    def _forces(self,state,indices):
        forces=[(0.,)*3]*len(state.ids);moments={row[0]:row[1:] for row in self.dipoles};magnitude=Fraction(self.magnitude)
        for i in indices:
            if self.mode=='velocity':
                vector=state.velocities[i];largest=max(map(abs,vector))
                if not largest or hypot(*vector)<=self.speed_threshold:continue
                norm=hypot(*(v/largest for v in vector));forces[i]=tuple(_finite(magnitude*Fraction(v)/Fraction(largest)/Fraction(norm)) for v in vector)
            else:
                vector=self.direction if self.mode=='quat' else moments[state.types[i]]
                if self.mode=='quat' or self.dipole_frame=='body':
                    denominator=()
                    if self.mode=='quat':
                        largest=max(map(abs,vector));denominator=(largest,hypot(*(v/largest for v in vector)))
                    forces[i]=tuple(_contract(lambda row=row:((self.magnitude,r,v) for r,v in zip(row,vector)),denominator) for row in matrix(state.quaternions[i]))
                else:forces[i]=tuple(_finite(magnitude*Fraction(v)) for v in vector)
        return tuple(forces)

    def _evaluate(self,state,tally):
        indices=self._owners(state);forces=self._forces(state,indices);lower=None
        if tally is not None and self.virial_mode=='position':
            components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));moments=tuple(_contract(lambda:((state.positions[i][a],forces[i][b]) for i in indices),()) for a,b in components)
            for k,value in enumerate(moments[:6]):tally[k]+=value
            lower=moments[6:]
        return Evaluation(0.,forces,virial_lower=lower)

    def total_force(self,state):
        forces=self.evaluate(state).forces
        return tuple(_contract(lambda:((row[k],) for row in forces),()) for k in range(3))

    def mechanical_power(self,state):
        forces=self.evaluate(state).forces
        return _contract(lambda:((v,f) for velocity,force in zip(state.velocities,forces) for v,f in zip(velocity,force)),())

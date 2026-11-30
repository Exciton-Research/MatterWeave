"""Intrinsic active torques aligning a finite particle with its velocity."""

from dataclasses import dataclass,field
from fractions import Fraction
from math import hypot,isfinite

from .core import Evaluation
from .heat_flux import _contract
from .potentials import _VirialPotential
from .rotation import matrix
from .self_propulsion import SelfPropulsion


def _finite(value,label):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('self-alignment '+label+' exceeds finite range') from exc
    if not isfinite(result):raise ValueError('self-alignment '+label+' exceeds finite range')
    return result


@dataclass(frozen=True)
class SelfAlignment(_VirialPotential):
    magnitude: float
    mode: str = 'quat'
    particles: tuple = None
    direction: tuple = None
    dipoles: tuple = ()
    dipole_frame: str = 'world'
    region: object = None
    max_atoms: int = 1000000
    step_offset: int = 0
    _drive: object = field(init=False,repr=False,compare=False)

    dynamics_only=True
    velocity_dependent=True
    protocol_absolute_steps=True

    def __post_init__(self):
        if self.mode not in ('quat','dipole'):raise ValueError('self-alignment mode must be quat or dipole')
        try:probe=SelfPropulsion(self.magnitude,mode=self.mode,particles=self.particles,direction=self.direction,dipoles=self.dipoles,dipole_frame=self.dipole_frame,region=self.region,max_atoms=self.max_atoms,step_offset=self.step_offset,virial_mode='none')
        except ValueError as exc:raise ValueError(str(exc).replace('self-propulsion','self-alignment')) from exc
        for name in ('magnitude','particles','direction','dipoles','region','max_atoms'):object.__setattr__(self,name,getattr(probe,name))
        object.__setattr__(self,'_drive',probe)

    def _owners(self,state):
        try:indices=self._drive._owners(state)
        except ValueError as exc:raise ValueError(str(exc).replace('self-propulsion','self-alignment')) from exc
        if any(state.radii is None and (state.semiaxes is None or not any(state.semiaxes[i])) for i in indices):raise ValueError('self-alignment requires selected finite-size particles')
        return indices

    def _evaluate(self,state,tally):
        indices=self._owners(state);torques=[(0.,)*3]*len(state.ids);moments={row[0]:row[1:] for row in self.dipoles}
        for i in indices:
            velocity=state.velocities[i];vector=self.direction if self.mode=='quat' else moments[state.types[i]];denominator=()
            if self.mode=='quat':
                largest=max(map(abs,vector));denominator=(largest,hypot(*(v/largest for v in vector)))
            rotation=matrix(state.quaternions[i]) if self.mode=='quat' or self.dipole_frame=='body' else ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
            values=[]
            for a,b in ((1,2),(2,0),(0,1)):
                # Form the complete rotated cross product before rounding.
                # Neither a dimensional orientation nor an unscaled cross
                # product has to fit if the final active torque is finite.
                def terms():
                    for component in range(3):
                        yield (self.magnitude,rotation[a][component],vector[component],velocity[b])
                        yield (-self.magnitude,rotation[b][component],vector[component],velocity[a])
                exact=Fraction(0)
                for factors in terms():
                    term=Fraction(1)
                    for value in factors:term*=Fraction(value)
                    exact+=term
                for value in denominator:exact/=Fraction(value)
                values.append(_finite(exact,'torque'))
            torques[i]=tuple(values)
        return Evaluation(0.,((0.,)*3,)*len(state.ids),torques=tuple(torques))

    def total_torque(self,state):
        torques=self.evaluate(state).torques
        return tuple(_contract(lambda:((row[k],) for row in torques),()) for k in range(3))

    def mechanical_power(self,state):
        torques=self.evaluate(state).torques
        if state.radii is not None:return _contract(lambda:((t,w) for torque,omega in zip(torques,state.angular_velocities) for t,w in zip(torque,omega)),())
        exact=Fraction(0)
        if state.semiaxes is not None:
            for q,momentum,inertia,torque in zip(state.quaternions,state.angular_momenta,state.principal_moments_of_inertia,torques):
                if not any(torque):continue
                rotation=matrix(q)
                for axis in range(3):
                    body_torque=sum((Fraction(torque[k])*Fraction(rotation[k][axis]) for k in range(3)),Fraction(0));body_momentum=sum((Fraction(momentum[k])*Fraction(rotation[k][axis]) for k in range(3)),Fraction(0));exact+=body_torque*body_momentum/Fraction(inertia[axis])
        return _finite(exact,'power')

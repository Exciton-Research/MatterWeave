"""Nonconservative cosine acceleration for periodic-perturbation dynamics."""

from dataclasses import dataclass
from math import cos,pi,remainder

from .core import Evaluation
from .gyration_spring import _particles
from .heat_flux import _contract
from .interactions import _number
from .mass_rotation import _sum
from .potentials import _VirialPotential
from .structure import _positive_integer


@dataclass(frozen=True)
class CosineAcceleration(_VirialPotential):
    """Apply Fx=m*A*cos(2*pi*z/Lz), with no potential energy or torque.

    This external drive has nonzero curl and supplies mechanical work.
    Its force is available during dynamics only, with source-default zero
    virial or an explicit position moment. It cannot be energy-minimized.
    """
    amplitude: float
    particles: tuple = None
    virial_mode: str = 'none'
    max_atoms: int = 1000000

    dynamics_only = True

    def __post_init__(self):
        _number(self.amplitude,'cosine acceleration');limit=_positive_integer(self.max_atoms,'max_atoms')
        if self.virial_mode not in ('none','position'):raise ValueError('cosine acceleration virial_mode must be none or position')
        object.__setattr__(self,'amplitude',float(self.amplitude));object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'particles',_particles(self.particles,limit))

    def _evaluate(self,state,tally):
        if state.cell is None:raise ValueError('cosine acceleration requires a current cell')
        selected=set(state.ids if self.particles is None else self.particles)
        if len(selected)>self.max_atoms:raise ValueError('cosine acceleration group exceeds max_atoms')
        if not selected.issubset(state.ids):raise ValueError('cosine acceleration selection contains missing particle IDs')
        length=state.cell.lengths[2];forces=[]
        for pid,mass,row in zip(state.ids,state.masses,state.positions):
            force=_contract(lambda:iter(((mass,self.amplitude,cos(2*pi*(remainder(row[2],length)/length))),)),()) if pid in selected and self.amplitude else 0.;forces.append((force,0.,0.))
        lower=None
        if tally is not None and self.virial_mode=='position':
            values=tuple(_contract(lambda:((row[k],force[0]) for row,force in zip(state.positions,forces)),()) for k in range(3));tally[0]+=values[0];lower=(values[1],values[2],0.)
        return Evaluation(0.,tuple(forces),virial_lower=lower)

    def total_force(self,state):
        return (_sum(row[0] for row in self.evaluate(state).forces),0.,0.)

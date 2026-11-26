"""Conservative uniform acceleration and force fields for selected particles."""

from dataclasses import dataclass
from math import isfinite

from .core import Evaluation
from .interactions import _number
from .potentials import _VirialPotential
from .pressure import _add_outer


@dataclass(frozen=True)
class UniformField(_VirialPotential):
    """Force m*acceleration + force, with energy -F dot unwrapped position.

    Body-force virial is excluded by default, as for LAMMPS fix gravity.
    virial_mode position includes the moment about the fixed origin.
    """

    acceleration: tuple = (0.,0.,0.)
    force: tuple = (0.,0.,0.)
    particles: tuple = None
    virial_mode: str = 'none'

    def __post_init__(self):
        for name in ('acceleration','force'):
            values = tuple(getattr(self,name))
            if len(values) != 3:
                raise ValueError('uniform fields need three Cartesian components')
            for value in values:
                _number(value,name)
            object.__setattr__(self,name,tuple(map(float,values)))
        if self.virial_mode not in ('none','position'):
            raise ValueError('field virial_mode must be none or position')
        if self.particles is not None:
            ids = tuple(self.particles)
            if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('field particles must be distinct integer IDs')
            object.__setattr__(self,'particles',ids)

    def _evaluate(self,state,tally):
        selected = set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):
            raise ValueError('field selection contains unknown particle IDs')
        energy,forces = 0.,[]
        lower = [0.]*3 if tally is not None and self.virial_mode == 'position' else None
        for pid,mass,x in zip(state.ids,state.masses,state.positions):
            force = tuple(mass*a+f for a,f in zip(self.acceleration,self.force)) if pid in selected else (0.,0.,0.)
            forces.append(force)
            energy -= sum(a*b for a,b in zip(force,x))
            if tally is not None and self.virial_mode == 'position':
                _add_outer(tally,x,force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k] += x[a]*force[b]
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):
            raise ValueError('external-field energy or force exceeds the finite range')
        return Evaluation(energy,tuple(forces),virial_lower=tuple(lower) if lower is not None else None)

"""Complete bare Coulomb molecular corrections for composition with full solvers."""

from dataclasses import dataclass
from math import fsum,hypot,log

from .core import Evaluation
from .interactions import _number
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_coulomb_exclusions
from .special_radial import _from_log


@dataclass(frozen=True)
class CoulombExclusions(_VirialPotential):
    """Sum (weight-1)*qi*qj/(dielectric*r) over explicit molecular pairs.

    Ordinary exclusions select the nearest physical pair. A PeriodicImages
    wrapper with ImageSpecialBonds selects explicit translated pairs and
    self images. Every selected pair is evaluated without a distance cutoff.
    """
    dielectric: float = 1.
    special_bonds: object = None
    uses_charges = True

    def __post_init__(self):
        _number(self.dielectric,'Coulomb exclusion dielectric',positive=True)
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):raise ValueError('Coulomb exclusions require a SpecialBonds topology')
        object.__setattr__(self,'dielectric',float(self.dielectric))

    def _evaluate(self,state,tally):
        forces=[[0.,0.,0.] for _ in state.ids];energies=[];ld=log(self.dielectric)
        for i,j,delta,weight in _coulomb_exclusions(state,self.special_bonds):
            a,b=state.charges[i],state.charges[j];coefficient=weight-1.
            if not a or not b or not coefficient:continue
            r=hypot(*delta)
            if not r:raise ValueError('active bare Coulomb exclusions overlap')
            sign=(1 if (a>0)==(b>0) else -1)*(1 if coefficient>0 else -1)
            magnitude=log(abs(coefficient))+log(abs(a))+log(abs(b))-ld-log(r)
            energy=_from_log(sign,magnitude);force=_from_log(sign,magnitude-log(r));energies.append(energy)
            addition=tuple(force*d/r for d in delta)
            if i!=j:
                for axis,value in enumerate(addition):forces[i][axis]+=value;forces[j][axis]-=value
            if tally is not None:_add_outer(tally,delta,addition)
        return Evaluation(fsum(energies),tuple(map(tuple,forces)))

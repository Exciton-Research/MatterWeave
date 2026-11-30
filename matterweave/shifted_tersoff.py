"""Bond-length shifts for Tersoff, nuclear-blended and modified variants."""

from dataclasses import dataclass

from .covalent import Tersoff,TersoffMixture,TersoffZBLMixture
from .interactions import _number
from .potentials import _VirialPotential
from .tersoff_modified import TersoffModified,TersoffModifiedMixture


@dataclass(frozen=True)
class ShiftedTersoff(_VirialPotential):
    """Evaluate radial functions at r+shift, retaining actual bond angles."""

    pair: object
    shift: float

    def __post_init__(self):
        if not isinstance(self.pair,(Tersoff,TersoffMixture,TersoffZBLMixture,TersoffModified,TersoffModifiedMixture)):
            raise ValueError('bond-length shift requires a supported Tersoff model')
        _number(self.shift,'bond-length shift')
        if self.cutoff <= 0:
            raise ValueError('bond-length shift must leave a positive search cutoff')

    @property
    def cutoff(self):
        return self.pair.cutoff-self.shift

    def _evaluate(self,state,tally):
        return Tersoff._evaluate(self.pair,state,tally,radial_shift=self.shift)

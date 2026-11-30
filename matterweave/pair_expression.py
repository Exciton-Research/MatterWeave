"""Custom finite-cutoff central pair energies with analytic derivatives."""

from dataclasses import dataclass,field
from math import isfinite

from .expressions import RadialExpression
from .interactions import _RadialPair


@dataclass(frozen=True)
class ExpressionPair(_RadialPair):
    """Formula in absolute distance r, with cutoff rc and optional constants.

    Compose explicit typed children through RadialMixture. Molecular
    weights multiply the complete shifted energy and force.
    """
    expression: str
    cutoff: float = 2.5
    parameters: tuple = ()
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    _formula: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        self._validate();formula=RadialExpression(self.expression,self.parameters)
        object.__setattr__(self,'parameters',formula.parameters)
        object.__setattr__(self,'_formula',formula)

    def radial(self,r):
        value,derivative=self._formula.at(r,self.cutoff)
        return value,-derivative

    def _cutoff_values(self):
        value,derivative=self._formula.at(self.cutoff,self.cutoff,differentiate=self.cutoff_mode=='force_shift')
        return value,-derivative

    def _evaluate(self,state,tally):
        result=super()._evaluate(state,tally)
        if (not isfinite(result.energy) or not all(isfinite(f) for row in result.forces for f in row)
                or (tally is not None and not all(map(isfinite,tally)))):
            raise ValueError('pair expression energy, force or virial exceeds the finite range')
        return result

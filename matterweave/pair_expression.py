"""Custom finite-cutoff central pair energies with analytic derivatives."""

from dataclasses import dataclass,field
from math import isfinite,sqrt

from .expressions import RadialExpression
from .interactions import _RadialPair
from .interactions import _number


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
        self._validate();formula=RadialExpression(self.expression,self.parameters,pair_functions=True)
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


class _ParticleExpressionPair(ExpressionPair):
    variable_inputs=True

    def __post_init__(self):
        self._validate();formula=RadialExpression(self.expression,self.parameters,inputs=self.input_names,pair_functions=True)
        object.__setattr__(self,'parameters',formula.parameters);object.__setattr__(self,'_formula',formula)

    def _particle_radial(self,state,i,j,r):
        value,derivative=self._formula.at(r,self.cutoff,variables=self._inputs(state,i,j))
        return value,-derivative

    def _particle_cutoff(self,state,i,j):
        value,derivative=self._formula.at(self.cutoff,self.cutoff,differentiate=self.cutoff_mode=='force_shift',
            variables=self._inputs(state,i,j))
        return value,-derivative

    def _evaluate(self,state,tally):
        if hasattr(self,'validate_state'):self.validate_state(state)
        return super()._evaluate(state,tally)


@dataclass(frozen=True)
class ChargeExpressionPair(_ParticleExpressionPair):
    """Formula in r, qi and qj; charges are scaled by 1/sqrt(dielectric).

    Uses Coulomb molecular weights on the complete expression. No self,
    reciprocal or bare exclusion correction is added implicitly.
    """
    dielectric: float = 1.
    input_names=('qi','qj')
    uses_charges=True
    coulomb_weights=True

    def __post_init__(self):
        _number(self.dielectric,'charge-expression dielectric',positive=True)
        object.__setattr__(self,'dielectric',float(self.dielectric))
        super().__post_init__()

    def _inputs(self,state,i,j):
        scale=sqrt(1./self.dielectric)
        return dict(qi=state.charges[i]*scale,qj=state.charges[j]*scale)


@dataclass(frozen=True)
class SphereExpressionPair(_ParticleExpressionPair):
    """Formula in r, radi and radj using current physical sphere radii."""
    input_names=('radi','radj')

    def validate_state(self,state):
        if state.radii is None:raise ValueError('sphere pair expressions require actual spherical particle radii')

    def _inputs(self,state,i,j):
        self.validate_state(state)
        return dict(radi=state.radii[i],radj=state.radii[j])

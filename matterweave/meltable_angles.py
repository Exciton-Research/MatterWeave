"""Two-state meltable wormlike-chain bending with stable partition sums."""

from dataclasses import dataclass
from math import exp, expm1, isfinite, log1p, pi

from .angle_models import _AngleLaw
from .interactions import _number, _Typed, _typed_terms
from .potentials import HarmonicAngles


class _MeltableLaw(_AngleLaw):
    def __init__(self, angles, k1, k2, melting, thermal):
        self.angles=HarmonicAngles(angles,1.,pi).angles
        for value in (k1,k2,melting):_number(value,'meltable bending coefficient')
        _number(thermal,'meltable bending thermal energy',positive=True)
        self.k1,self.k2,self.melting,self.thermal=map(float,(k1,k2,melting,thermal))
        self.reference_log=log1p(exp(-abs(self.melting)/self.thermal))

    def radial(self,c,s):
        # Recover 1+cos(theta) from the sine near the extended-chain endpoint.
        x=1+c if c>=0. else s*s/(1-c)
        first,second=self.k1*x,self.melting+self.k2*x
        if not isfinite(first) or not isfinite(second):
            raise ValueError('meltable bending energies exceed the finite range')
        z=exp(-abs(second-first)/self.thermal)
        if first<=second:w1,w2=1/(1+z),z/(1+z)
        else:w1,w2=z/(1+z),1/(1+z)
        derivative=w1*self.k1+w2*self.k2
        base,delta=(self.k1,self.k2-self.k1) if self.melting>=0. else (self.k2,self.k1-self.k2)
        change=-delta*x/self.thermal
        if abs(change)<.5:
            weight=exp(-abs(self.melting)/self.thermal)
            energy=base*x-self.thermal*log1p((weight/(1+weight))*expm1(change))
        else:
            if first<=second:
                relative=self.k1*x if self.melting>=0. else self.k1*x-self.melting
            else:
                relative=self.melting+self.k2*x if self.melting>=0. else self.k2*x
            energy=relative+self.thermal*(self.reference_log-log1p(z))
        if not isfinite(energy) or not isfinite(derivative):
            raise ValueError('meltable bending energy or force exceeds the finite range')
        return energy,derivative

    def _evaluate(self,state,tally):
        result=super()._evaluate(state,tally)
        if not isfinite(result.energy) or not all(isfinite(x) for row in result.forces for x in row):
            raise ValueError('meltable bending energy or force exceeds the finite range')
        return result


@dataclass(frozen=True)
class MeltableWormlikeAngles(_Typed):
    """Typed rows (i,j,k,type); coefficients (type,k1,k2,melting,T).

    E is the two-state angular free energy, shifted to zero at theta=pi.
    boltzmann*T must be positive; reduced-unit boltzmann defaults to one.
    """
    angles: tuple
    coefficients: tuple
    boltzmann: float = 1.

    def __post_init__(self):
        _number(self.boltzmann,'meltable bending Boltzmann constant',positive=True)
        topology,coefficients,terms=_typed_terms(self.angles,self.coefficients,3,
            lambda angles,k1,k2,melting,temperature:_MeltableLaw(angles,k1,k2,melting,temperature*self.boltzmann))
        object.__setattr__(self,'angles',topology)
        object.__setattr__(self,'coefficients',coefficients)
        object.__setattr__(self,'_terms',terms)

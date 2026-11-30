"""CHARMM energy switching for the Beutler soft-core LJ pair term."""

from dataclasses import dataclass
from decimal import Decimal,localcontext
from fractions import Fraction

from .softcore_accumulation import _pair_result
from .interactions import _number
from .softcore_lj import SoftCoreLennardJones,_finite


@dataclass(frozen=True)
class SoftCoreCharmmLennardJones(SoftCoreLennardJones):
    """Ordinary pair term; explicit CHARMM dihedral 1-4 terms are unchanged."""
    inner: float = 2.

    def __post_init__(self):
        super().__post_init__();_number(self.inner,'soft-core CHARMM inner cutoff',nonnegative=True)
        if self.inner>=self.cutoff:raise ValueError('soft-core CHARMM inner cutoff must be below the outer cutoff')
        object.__setattr__(self,'inner',float(self.inner))

    def _values(self,r,derivative,weight=1.,_raw=False):
        _number(r,'soft-core CHARMM distance',nonnegative=True);r=float(r)
        if not self.epsilon or not weight or r>=self.cutoff or not self.activation and not derivative:return 0. if derivative else (0.,0.)
        radius=Fraction(r);lam=Fraction(self.activation);alpha=Fraction(self.softness);sixth=(radius/Fraction(self.sigma))**6;den=alpha*(1-lam)**2+sixth
        if not den:raise ValueError('active unsoftened CHARMM LJ centers overlap')
        switch=Fraction(1);slope=Fraction(0)
        if r>self.inner:
            outer=Fraction(self.cutoff)**2;inner=Fraction(self.inner)**2;squared=radius*radius;gap=outer-squared;width=outer-inner;switch=gap*gap*(outer+2*squared-3*inner)/width**3;slope=12*radius*gap*(inner-squared)/width**3
        epsilon=Fraction(self.epsilon)*Fraction(weight);energy=4*epsilon*(1-den)/den**2
        with localcontext() as ctx:
            ctx.prec=120
            def decimal(value):return Decimal(value.numerator)/Decimal(value.denominator)
            if derivative:
                if not lam:
                    if not energy or self.exponent>1:return 0.
                    if self.exponent<1:raise ValueError('soft-core CHARMM activation derivative diverges at zero activation')
                    return _finite(decimal(energy*switch))
                numerator=Fraction(self.exponent)*(1-den)*den+2*alpha*lam*(1-lam)*(2-den)
                return _finite(self._scale*decimal(4*epsilon*numerator*switch/(lam*den**3)))
            force=24*epsilon*sixth*(2-den)/(radius*den**3) if radius else Fraction(0)
            return _pair_result(self._scale*decimal(energy*switch),self._scale*decimal(force*switch-energy*slope),_raw)

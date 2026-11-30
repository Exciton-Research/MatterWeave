"""Beutler soft-core class-2 Lennard-Jones 9-6 interactions."""

from dataclasses import dataclass
from decimal import Decimal,localcontext
from fractions import Fraction

from .softcore_accumulation import _pair_result
from .interactions import _number
from .softcore_lj import SoftCoreLennardJones,_finite


@dataclass(frozen=True)
class SoftCoreClass2LennardJones(SoftCoreLennardJones):
    """U=epsilon*activation**exponent*(2*D**(-3/2)-3/D).

    D=softness*(1-activation)**2+(r/sigma)**6. Sigma is the
    minimum-energy separation of the fully activated 9-6 potential.
    """

    def _values(self,r,derivative,weight=1.,_raw=False):
        _number(r,'soft-core class-2 distance',nonnegative=True);r=float(r)
        if not self.epsilon or not self.activation and not derivative:return 0. if derivative else (0.,0.)
        with localcontext() as ctx:
            ctx.prec=120;D=Decimal;radius=Fraction(r);lam=Fraction(self.activation);alpha=Fraction(self.softness);sixth=(radius/Fraction(self.sigma))**6;den=alpha*(1-lam)**2+sixth
            if not den:raise ValueError('active unsoftened class-2 Lennard-Jones cores overlap')
            def decimal(value):return D(value.numerator)/D(value.denominator)
            root=decimal(den).sqrt();den_decimal=decimal(den);epsilon=Fraction(self.epsilon)*Fraction(weight)
            # Rationalized differences retain small finite zeros of the
            # energy, force and activation derivative before rounding.
            base=decimal(epsilon*(4-9*den))/(den_decimal*root*(2+3*root))
            if derivative:
                if not lam:
                    if den==Fraction(4,9):return 0.
                    if self.exponent<1:raise ValueError('soft-core class-2 activation derivative diverges at zero activation')
                    return _finite(base) if self.exponent==1 else 0.
                common=6*alpha*lam*(1-lam);a=2*Fraction(self.exponent)*den+common;b=3*Fraction(self.exponent)*den+common;value=self._scale*decimal(epsilon*(a*a-b*b*den)/(lam*den*den))/(root*(decimal(a)+decimal(b)*root));return _finite(value)
            force=self._scale*decimal(18*epsilon*sixth*(1-den)/(radius*den*den))/(root*(1+root)) if radius else D(0)
            return _pair_result(self._scale*base,force,_raw)

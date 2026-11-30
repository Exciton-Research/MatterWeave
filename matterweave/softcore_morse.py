"""Activated Morse potential with a force-regularized soft core."""

from dataclasses import dataclass
from decimal import Decimal,localcontext
from fractions import Fraction

from .softcore_accumulation import _pair_result
from .interactions import _RadialPair,_number
from .softcore_lj import SoftCoreLennardJones,_finite
from .structure import _positive_integer


def _exp(value):
    if value>10000:raise ValueError('soft-core Morse value exceeds finite range')
    return Decimal(0) if value < -10000 else value.exp()


def _expm1(value):
    if abs(value)>=Decimal('.1'):return _exp(value)-1
    term=total=value
    for k in range(2,1000):
        term*=value/k;next_value=total+term
        if next_value==total:return total
        total=next_value
    raise ValueError('soft-core Morse exponential did not converge')


@dataclass(frozen=True)
class SoftCoreMorse(_RadialPair):
    """Source morse/soft, with raw right-hand activation derivatives at the join."""
    depth: float = 1.
    alpha: float = 1.
    length: float = 1.
    activation: float = .5
    exponent: int = 4
    transition_activation: float = .9
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    max_atoms: int = 1000000
    max_pairs: int = 1000000

    def __post_init__(self):
        self._validate()
        for name in ('depth','alpha','length','activation','transition_activation'):
            _number(getattr(self,name),'soft-core Morse '+name,nonnegative=True);object.__setattr__(self,name,float(getattr(self,name)))
        if self.activation>1:raise ValueError('soft-core Morse activation must be between zero and one')
        if not 0<self.transition_activation<1:raise ValueError('soft-core Morse transition_activation must be between zero and one, excluding endpoints')
        for name in ('exponent','max_atoms','max_pairs'):object.__setattr__(self,name,_positive_integer(getattr(self,name),name))

    def _values(self,r,derivative,weight=1.,_raw=False):
        _number(r,'soft-core Morse distance',nonnegative=True);r=float(r)
        if not self.depth or not weight or not self.activation and (not derivative or self.exponent>1):return 0. if derivative else (0.,0.)
        with localcontext() as ctx:
            ctx.prec=400
            def decimal(value):return Decimal(value.numerator)/Decimal(value.denominator)
            def difference(first,second):
                return _exp(first)*(-_expm1(second-first)) if first>=second else -_exp(second)*(-_expm1(first-second))
            alpha=Fraction(self.alpha);u=alpha*Fraction(r);v=alpha*Fraction(self.length);lam=Fraction(self.activation);join=Fraction(self.transition_activation);depth=decimal(Fraction(self.depth)*Fraction(weight));a=Decimal(self.alpha);low=lam<join
            if derivative and not low:
                b=-2*depth*_exp(decimal(2*v-3*u))*(-_expm1(decimal(-v)))/3 if v else Decimal(0)
                return _finite(-b/decimal(1-join))
            scale=Decimal(0)
            if low:
                scale=Decimal(self.exponent)*(decimal(lam).ln()-decimal(join).ln()) if lam else -decimal(join).ln()
                if derivative and lam:scale+=Decimal(self.exponent).ln()-decimal(lam).ln()
            first=scale+decimal(2*(v-u));second=scale+decimal(v-u);base=depth*(_exp(first)-2*_exp(second));b=-2*depth*_exp(scale+decimal(2*v-3*u))*(-_expm1(decimal(-v)))/3 if v else Decimal(0)
            if derivative:return _finite(base+b)
            # Factor out 1-exp(-alpha*r), preserving the exact zero-force core.
            soft_force=2*a*depth*(-_expm1(decimal(-u)))*(difference(first,second)-_exp(scale+decimal(v-2*u))) if u and alpha else Decimal(0)
            if low:return _pair_result(base+b,soft_force,_raw)
            blend=decimal((1-lam)/(1-join));force=soft_force-3*a*b*decimal((lam-join)/(1-join))
            return _pair_result(base+blend*b,force,_raw)

    radial=SoftCoreLennardJones.radial
    activation_derivative=SoftCoreLennardJones.activation_derivative
    _neighbors=SoftCoreLennardJones._neighbors
    _evaluate=SoftCoreLennardJones._evaluate

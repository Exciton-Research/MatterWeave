"""Beutler soft-core Coulomb real-space Ewald contributions."""

from dataclasses import dataclass
from decimal import Decimal,localcontext
from fractions import Fraction

from .ewald_real import _kernels,ROOT_PI
from .softcore_accumulation import _pair_result
from .interactions import _number
from .softcore_coulomb import SoftCoreCoulomb
from .softcore_lj import _finite


@dataclass(frozen=True)
class SoftCoreEwaldReal(SoftCoreCoulomb):
    """lambda**n*Q*(erfc(g*r)-1+w)/sqrt(a*(1-lambda)**2+r*r).

    Reciprocal, self and background terms are separate models. Molecular
    corrections replace the bare soft core, rather than scaling erfc.
    """
    screening: float = .8
    screened_molecular_correction=True

    def __post_init__(self):
        super().__post_init__();_number(self.screening,'soft-core Ewald screening',nonnegative=True);object.__setattr__(self,'screening',float(self.screening))

    def _values(self,r,derivative,weight=1.,charge_product=1.,_raw=False):
        _number(r,'soft-core Ewald distance',nonnegative=True);_number(weight,'soft-core Ewald Coulomb weight',nonnegative=True);r=float(r)
        if weight>1:raise ValueError('soft-core Ewald Coulomb weight must be between zero and one')
        if not self.coupling or not charge_product or not self.activation and not derivative:return 0. if derivative else (0.,0.)
        radius=Fraction(r);lam=Fraction(self.activation);softness=Fraction(self.softness);core=softness*(1-lam)**2;den=radius*radius+core;prefactor=Fraction(self.coupling)*Fraction(charge_product)/Fraction(self.dielectric)
        with localcontext() as ctx:
            ctx.prec=120
            def decimal(value):return Decimal(value.numerator)/Decimal(value.denominator)
            if not den:
                value=_kernels(0.,self.screening,weight)[0]
                if derivative:
                    if self.softness and lam==1 and value:raise ValueError('activation derivative is undefined at an excluded endpoint overlap')
                    if not lam:
                        if not value or self.exponent>1:return 0.
                        if self.exponent<1:raise ValueError('soft-core Ewald activation derivative diverges at zero activation')
                        return _finite(decimal(prefactor*value))
                    return _finite(self._scale*decimal(prefactor*value*Fraction(self.exponent)/lam))
                return _pair_result(self._scale*decimal(prefactor*value),0.,_raw)
            root=decimal(den).sqrt()
            if radius:
                b0,b1,_,_=_kernels(r,self.screening,weight);coefficient=radius*b0;force_term=radius*radius*b1-b0*core/den
            else:coefficient=Fraction(weight);force_term=2*Fraction(self.screening)/Fraction(ROOT_PI)
            if derivative:
                if not lam:
                    if not coefficient or self.exponent>1:return 0.
                    if self.exponent<1:raise ValueError('soft-core Ewald activation derivative diverges at zero activation')
                    return _finite(decimal(prefactor*coefficient)/root)
                numerator=Fraction(self.exponent)*den+lam*softness*(1-lam)
                return _finite(self._scale*decimal(prefactor*coefficient*numerator/(lam*den))/root)
            return _pair_result(self._scale*decimal(prefactor*coefficient)/root,self._scale*decimal(prefactor*force_term)/root,_raw)

    def pair_values(self,r,first_charge,second_charge,*,coulomb_weight=1.):
        for value in (first_charge,second_charge):_number(value,'soft-core Ewald charge')
        return self._values(r,False,coulomb_weight,Fraction(float(first_charge))*Fraction(float(second_charge)))

    def activation_derivative(self,r,*,first_charge=1.,second_charge=1.,coulomb_weight=1.):
        for value in (first_charge,second_charge):_number(value,'soft-core Ewald charge')
        return self._values(r,True,coulomb_weight,Fraction(float(first_charge))*Fraction(float(second_charge)))

    def _evaluate(self,state,tally):
        from .softcore_accumulation import _evaluate_softcore
        return _evaluate_softcore(self,state,tally,zero_corrections=True,error='soft-core Ewald force is undefined at overlapping centers')

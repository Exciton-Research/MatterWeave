"""Charge-dependent quadratic Gapsys Coulomb smoothing."""

from dataclasses import dataclass,field
from decimal import Decimal,localcontext
from fractions import Fraction

from .softcore_accumulation import _pair_result
from .interactions import _RadialPair,_number
from .softcore_coulomb import SoftCoreCoulomb
from .softcore_lj import _finite
from .structure import _positive_integer


@dataclass(frozen=True)
class GapsysCoulomb(_RadialPair):
    """Coulomb outside R, quadratic energy inside the charge-dependent R.

    R=radius_scale*(1+charge_scale*abs(qi*qj))*activation**(1/6).
    Activation zero gives ordinary Coulomb; it does not deactivate charges.
    """
    activation: float = .5
    radius_scale: float = .75
    charge_scale: float = 1.
    dielectric: float = 1.
    coupling: float = 1.
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    max_atoms: int = 1000000
    max_pairs: int = 1000000
    _root: object = field(init=False,repr=False,compare=False)
    uses_charges=True
    coulomb_weights=True
    variable_inputs=True

    def __post_init__(self):
        self._validate()
        for name in ('activation','radius_scale','charge_scale','dielectric','coupling'):
            _number(getattr(self,name),'Gapsys Coulomb '+name,positive=name in ('radius_scale','charge_scale','dielectric'),nonnegative=name in ('activation','coupling'));object.__setattr__(self,name,float(getattr(self,name)))
        if self.activation>1:raise ValueError('Gapsys Coulomb activation must be between zero and one')
        for name in ('max_atoms','max_pairs'):object.__setattr__(self,name,_positive_integer(getattr(self,name),name))
        with localcontext() as ctx:
            ctx.prec=120;value=Decimal(self.activation);root=value if value in (0,1) else (value.ln()/6).exp()
        object.__setattr__(self,'_root',root)

    def _inner_base(self,charge_product):
        return Fraction(self.radius_scale)*(1+Fraction(self.charge_scale)*abs(Fraction(charge_product)))

    def _inner(self,charge_product):
        value=self._inner_base(charge_product);return (Decimal(value.numerator)/Decimal(value.denominator))*self._root

    def inner_radius(self,first_charge=1.,second_charge=1.):
        for value in (first_charge,second_charge):_number(value,'Gapsys Coulomb charge')
        with localcontext() as ctx:
            ctx.prec=120;return _finite(self._inner(Fraction(float(first_charge))*Fraction(float(second_charge))))

    def _values(self,r,derivative,weight=1.,charge_product=1.,_raw=False):
        _number(r,'Gapsys Coulomb distance',nonnegative=True);r=float(r)
        if not self.coupling or not weight or not charge_product:return 0. if derivative else (0.,0.)
        with localcontext() as ctx:
            ctx.prec=120;radius=Decimal(r);base=self._inner_base(charge_product);sixth=base**6*Fraction(self.activation);radial_sixth=Fraction(r)**6;prefactor=Fraction(self.coupling)*Fraction(weight)*Fraction(charge_product)/Fraction(self.dielectric)
            def decimal(value):return Decimal(value.numerator)/Decimal(value.denominator)
            q=decimal(prefactor)
            if radial_sixth>=sixth:
                if not radius:raise ValueError('unsmoothed Coulomb centers overlap')
                return 0. if derivative else _pair_result(q/radius,q/radius**2,_raw)
            inner=decimal(base)*self._root
            # Rationalize R-r using R**6, which is an exact rational input.
            # This retains a small activation derivative even when R rounds to r.
            denominator=sum((inner**(5-k)*(radius**k if k else Decimal(1)) for k in range(6)),Decimal(0));gap=decimal(sixth-radial_sixth)/(denominator*inner)
            if derivative:return _finite(-q*gap*gap/(2*Decimal(self.activation)*inner))
            return _pair_result(q*(1+gap+gap*gap)/inner,q*(1+2*gap)/inner**2,_raw)

    # Both charge models share geometric accumulation and portable input handling.
    radial=SoftCoreCoulomb.radial
    pair_values=SoftCoreCoulomb.pair_values
    activation_derivative=SoftCoreCoulomb.activation_derivative
    _weighted=SoftCoreCoulomb._weighted
    _particle_radial=SoftCoreCoulomb._particle_radial
    _particle_cutoff=SoftCoreCoulomb._particle_cutoff
    _neighbors=SoftCoreCoulomb._neighbors
    _evaluate=SoftCoreCoulomb._evaluate

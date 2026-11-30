"""Quadratic Gapsys smoothing of 12-6 and class-2 9-6 pair laws."""

from dataclasses import dataclass,field
from decimal import Decimal,localcontext
from fractions import Fraction

from .softcore_accumulation import _pair_result
from .interactions import _RadialPair,_number
from .softcore_lj import SoftCoreLennardJones,_finite
from .structure import _positive_integer


@dataclass(frozen=True)
class GapsysLennardJones(_RadialPair):
    """Outer LJ law with its quadratic Taylor continuation below R.

    R=smoothing*sigma*(26*activation/7)**(1/6). Activation zero
    recovers ordinary LJ; it does not remove the interaction.
    """
    epsilon: float = 1.
    sigma: float = 1.
    activation: float = .5
    smoothing: float = .85
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    max_atoms: int = 1000000
    max_pairs: int = 1000000
    _sixth: object = field(init=False,repr=False,compare=False)
    _inner: object = field(init=False,repr=False,compare=False)
    _power=12
    _repulsive=4
    _attractive=-4
    _radius_factor=Fraction(26,7)

    def __post_init__(self):
        self._validate()
        for name in ('epsilon','sigma','activation','smoothing'):
            _number(getattr(self,name),'Gapsys LJ '+name,positive=name in ('sigma','smoothing'),nonnegative=name in ('epsilon','activation'));object.__setattr__(self,name,float(getattr(self,name)))
        if self.activation>1:raise ValueError('Gapsys LJ activation must be between zero and one')
        for name in ('max_atoms','max_pairs'):object.__setattr__(self,name,_positive_integer(getattr(self,name),name))
        sixth=(Fraction(self.sigma)*Fraction(self.smoothing))**6*self._radius_factor*Fraction(self.activation)
        with localcontext() as ctx:
            ctx.prec=400;value=Decimal(sixth.numerator)/Decimal(sixth.denominator);inner=(value.ln()/6).exp() if value else Decimal(0)
        object.__setattr__(self,'_sixth',sixth);object.__setattr__(self,'_inner',inner)

    def inner_radius(self):return _finite(self._inner)

    def _values(self,r,derivative,weight=1.,_precision=400,_raw=False):
        _number(r,'Gapsys LJ distance',nonnegative=True);r=float(r)
        if not self.epsilon or not weight:return 0. if derivative else (0.,0.)
        radius=Fraction(r);epsilon=Fraction(self.epsilon)*Fraction(weight);sigma=Fraction(self.sigma);power=self._power
        if radius**6>=self._sixth:
            if not radius:raise ValueError('unsmoothed Lennard-Jones centers overlap')
            rep=epsilon*self._repulsive*(sigma/radius)**power;attr=epsilon*self._attractive*(sigma/radius)**6
            return 0. if derivative else _pair_result(rep+attr,(power*rep+6*attr)/radius,_raw)
        with localcontext() as ctx:
            ctx.prec=_precision
            def decimal(value):return Decimal(value.numerator)/Decimal(value.denominator)
            inner=self._inner if _precision==400 else (decimal(self._sixth).ln()/6).exp();x=Decimal(r);denominator=sum((inner**(5-k)*(x**k if k else Decimal(1)) for k in range(6)),Decimal(0));gap=decimal(self._sixth-radius**6)/(denominator*inner);s6=sigma**6/self._sixth
            if power==12:
                rep=epsilon*self._repulsive*s6*s6;attr=epsilon*self._attractive*s6
                # Combine rational coefficients before evaluating the gap polynomial.
                c0=decimal(rep+attr);c1=decimal(power*rep+6*attr);c2=decimal((power*(power+1)*rep+42*attr)/2);c3=decimal(power*(power+1)*(power+2)*rep+336*attr)
            else:
                rep=decimal(epsilon*self._repulsive*s6)*decimal(s6).sqrt();attr=decimal(epsilon*self._attractive*s6);c0=rep+attr;c1=power*rep+6*attr;c2=(power*(power+1)*rep+42*attr)/2;c3=power*(power+1)*(power+2)*rep+336*attr
            def cancelled(value,scale):return scale and abs(value)<scale*Decimal('1e-80')
            if derivative:
                scale=decimal(abs(power*(power+1)*(power+2)*rep)+abs(336*attr)) if power==12 else abs(power*(power+1)*(power+2)*rep)+abs(336*attr)
                if _precision==400 and cancelled(c3,scale):return self._values(r,True,weight,2000)
                return _finite(-c3*gap*gap/(12*Decimal(self.activation)))
            energy=c0+c1*gap+c2*gap*gap;force=c1+2*c2*gap
            # Stationary separations can cancel every leading coefficient.
            # Recompute the root as well as the polynomial before rounding.
            if _precision==400 and (cancelled(energy,abs(c0)+abs(c1*gap)+abs(c2*gap*gap)) or cancelled(force,abs(c1)+abs(2*c2*gap))):return self._values(r,False,weight,2000,_raw=_raw)
            return _pair_result(energy,force/inner,_raw)

    radial=SoftCoreLennardJones.radial
    activation_derivative=SoftCoreLennardJones.activation_derivative
    _neighbors=SoftCoreLennardJones._neighbors
    _evaluate=SoftCoreLennardJones._evaluate


@dataclass(frozen=True)
class GapsysClass2LennardJones(GapsysLennardJones):
    """Class-2 9-6 law with R=smoothing*sigma*(100*l/49)**(1/6)."""
    _power=9
    _repulsive=2
    _attractive=-3
    _radius_factor=Fraction(100,49)

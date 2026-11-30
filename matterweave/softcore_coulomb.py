"""Beutler soft-core Coulomb interactions with explicit charge fields."""

from dataclasses import dataclass,field
from decimal import Decimal,localcontext
from fractions import Fraction
from math import hypot

from .softcore_accumulation import _pair_result
from .interactions import _RadialPair,_number
from .neighbors import image_pairs
from .softcore_lj import _finite
from .structure import _positive_integer
from .zero_pair import ZeroPair,ZeroPairNeighbor


@dataclass(frozen=True)
class SoftCoreCoulomb(_RadialPair):
    """U=coupling*qi*qj*activation**exponent/(dielectric*sqrt(D)).

    D=softness*(1-activation)**2+r*r. Softness has length-squared
    units. Raw radial methods use unit charges; state evaluations use
    current physical charges and Coulomb molecular weights.
    """
    activation: float = .5
    exponent: float = 2.
    softness: float = 10.
    dielectric: float = 1.
    coupling: float = 1.
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    max_atoms: int = 1000000
    max_pairs: int = 1000000
    _scale: object = field(init=False,repr=False,compare=False)
    uses_charges=True
    coulomb_weights=True
    variable_inputs=True

    def __post_init__(self):
        self._validate()
        for name in ('activation','exponent','softness','dielectric','coupling'):
            _number(getattr(self,name),'soft-core Coulomb '+name,positive=name in ('exponent','dielectric'),nonnegative=name in ('activation','softness','coupling'));object.__setattr__(self,name,float(getattr(self,name)))
        if self.activation>1:raise ValueError('soft-core Coulomb activation must be between zero and one')
        for name in ('max_atoms','max_pairs'):object.__setattr__(self,name,_positive_integer(getattr(self,name),name))
        with localcontext() as ctx:
            ctx.prec=120;activation=Decimal(self.activation)
            if activation==0:scale=Decimal(0)
            elif activation==1:scale=Decimal(1)
            else:
                power=activation.ln()*Decimal(self.exponent);scale=Decimal(0) if power < -50000 else power.exp()
        object.__setattr__(self,'_scale',scale)

    def _values(self,r,derivative,weight=1.,charge_product=1.,_raw=False):
        _number(r,'soft-core Coulomb distance',nonnegative=True);r=float(r)
        if not self.coupling or not charge_product or not self.activation and not derivative:return 0. if derivative else (0.,0.)
        with localcontext() as ctx:
            ctx.prec=120;D=Decimal;radius=Fraction(r);lam=Fraction(self.activation);alpha=Fraction(self.softness);den=alpha*(1-lam)**2+radius**2
            if not den:raise ValueError('active unsoftened Coulomb centers overlap')
            def decimal(value):return D(value.numerator)/D(value.denominator)
            root=decimal(den).sqrt();prefactor=Fraction(self.coupling)*Fraction(weight)*Fraction(charge_product)/Fraction(self.dielectric)
            if derivative:
                if not lam:
                    if self.exponent<1:raise ValueError('soft-core Coulomb activation derivative diverges at zero activation')
                    return _finite(decimal(prefactor)/root) if self.exponent==1 else 0.
                return _finite(self._scale*decimal(prefactor*(Fraction(self.exponent)*den+alpha*lam*(1-lam))/(lam*den))/root)
            return _pair_result(self._scale*decimal(prefactor)/root,self._scale*decimal(prefactor*radius/den)/root,_raw)

    def radial(self,r):return self._values(r,False)

    def pair_values(self,r,first_charge,second_charge):
        for value in (first_charge,second_charge):_number(value,'soft-core Coulomb charge')
        return self._values(r,False,charge_product=Fraction(float(first_charge))*Fraction(float(second_charge)))

    def activation_derivative(self,r,*,first_charge=1.,second_charge=1.):
        for value in (first_charge,second_charge):_number(value,'soft-core Coulomb charge')
        return self._values(r,True,charge_product=Fraction(float(first_charge))*Fraction(float(second_charge)))

    def _weighted(self,state,i,j,r,weight):
        return self._values(r,False,weight,Fraction(float(state.charges[i]))*Fraction(float(state.charges[j])))

    def _particle_radial(self,state,i,j,r):return self._weighted(state,i,j,r,1.)

    def _particle_cutoff(self,state,i,j):return self._weighted(state,i,j,self.cutoff,1.)

    def _neighbors(self,state):
        if len(state.ids)>self.max_atoms:raise ValueError('soft-core Coulomb owners exceed max_atoms')
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        if getattr(state,'_sum_periodic_images',False):
            def rows():
                for n,(i,j,delta,_) in enumerate(image_pairs(state,self.cutoff,limit=state._image_limit)):
                    if n>=self.max_pairs:raise ValueError('soft-core Coulomb image pairs exceed max_pairs')
                    yield ZeroPairNeighbor(state.ids[i],state.ids[j],delta,hypot(*delta),self.cutoff,1.,1.)
            return rows()
        return ZeroPair(self.cutoff,search=self.search,max_atoms=self.max_atoms,max_pairs=self.max_pairs).neighbors(state)

    def _evaluate(self,state,tally):
        from .softcore_accumulation import _evaluate_softcore
        return _evaluate_softcore(self,state,tally,error='soft-core Coulomb force is undefined at overlapping centers')

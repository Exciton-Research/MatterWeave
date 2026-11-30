"""Beutler soft-core Lennard-Jones interactions and activation derivatives."""

from dataclasses import dataclass,field
from decimal import Decimal,localcontext
from fractions import Fraction
from math import hypot,isfinite

from .core import Evaluation
from .interactions import _RadialPair,_number
from .neighbors import image_pairs
from .special_bonds import _pair_weight
from .structure import _positive_integer
from .zero_pair import ZeroPair,ZeroPairNeighbor


def _finite(value):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('soft-core energy, force or activation derivative exceeds finite range') from exc
    if not isfinite(result):raise ValueError('soft-core energy, force or activation derivative exceeds finite range')
    return result


@dataclass(frozen=True)
class SoftCoreLennardJones(_RadialPair):
    """U=4*epsilon*activation**exponent*(D**-2-D**-1).

    D=softness*(1-activation)**2+(r/sigma)**6. The activation
    derivative refers to the raw radial energy, before cutoff shifts.
    """
    epsilon: float = 1.
    sigma: float = 1.
    activation: float = .5
    exponent: float = 2.
    softness: float = .5
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    max_atoms: int = 1000000
    max_pairs: int = 1000000
    _scale: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        self._validate()
        for name in ('epsilon','sigma','activation','exponent','softness'):
            _number(getattr(self,name),'soft-core '+name,positive=name in ('sigma','exponent'),nonnegative=name in ('epsilon','activation','softness'));object.__setattr__(self,name,float(getattr(self,name)))
        if self.activation>1:raise ValueError('soft-core activation must be between zero and one')
        for name in ('max_atoms','max_pairs'):object.__setattr__(self,name,_positive_integer(getattr(self,name),name))
        with localcontext() as ctx:
            ctx.prec=120;activation=Decimal(self.activation)
            if activation==0:scale=Decimal(0)
            elif activation==1:scale=Decimal(1)
            else:
                power=activation.ln()*Decimal(self.exponent)
                # All other factors formed from finite doubles can amplify
                # this by less than exp(50000), including core forces.
                scale=Decimal(0) if power < -50000 else power.exp()
        object.__setattr__(self,'_scale',scale)

    def _values(self,r,derivative,weight=1.):
        _number(r,'soft-core distance',nonnegative=True);r=float(r)
        if not self.epsilon or not self.activation and not derivative:return 0. if derivative else (0.,0.)
        with localcontext() as ctx:
            ctx.prec=120;D=Decimal;radius=Fraction(r);activation=Fraction(self.activation);alpha=Fraction(self.softness);sixth=(radius/Fraction(self.sigma))**6;denominator=alpha*(1-activation)**2+sixth
            if not denominator:raise ValueError('active unsoftened Lennard-Jones cores overlap')
            def decimal(value):return D(value.numerator)/D(value.denominator)
            epsilon=Fraction(self.epsilon)*Fraction(weight);base=4*epsilon*(1-denominator)/denominator**2
            if derivative:
                if not activation:
                    if denominator==1:return 0.
                    if self.exponent<1:raise ValueError('soft-core activation derivative diverges at zero activation')
                    return _finite(decimal(base)) if self.exponent==1 else 0.
                value=self._scale*decimal(4*epsilon*(Fraction(self.exponent)*(1-denominator)*denominator+2*alpha*activation*(1-activation)*(2-denominator))/(activation*denominator**3))
                return _finite(value)
            energy=self._scale*decimal(base);force=self._scale*decimal(24*epsilon*sixth*(2-denominator)/(radius*denominator**3)) if radius else D(0)
            return _finite(energy),_finite(force)

    def radial(self,r):return self._values(r,False)

    def activation_derivative(self,r):return self._values(r,True)

    def _neighbors(self,state):
        if len(state.ids)>self.max_atoms:raise ValueError('soft-core owners exceed max_atoms')
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        if getattr(state,'_sum_periodic_images',False):
            def rows():
                for n,(i,j,delta,_) in enumerate(image_pairs(state,self.cutoff,limit=state._image_limit)):
                    if n>=self.max_pairs:raise ValueError('soft-core image pairs exceed max_pairs')
                    yield ZeroPairNeighbor(state.ids[i],state.ids[j],delta,hypot(*delta),self.cutoff,1.,1.)
            return rows()
        return ZeroPair(self.cutoff,search=self.search,max_atoms=self.max_atoms,max_pairs=self.max_pairs).neighbors(state)

    def _evaluate(self,state,tally):
        lookup={pid:i for i,pid in enumerate(state.ids)};forces=[[Fraction(0)]*3 for _ in state.ids];energy=Fraction(0);work=[Fraction(0)]*6
        for row in self._neighbors(state):
            i,j=lookup[row.first],lookup[row.second];delta=row.displacement;r=row.distance;weight=_pair_weight(state,self.special_bonds,i,j,delta)
            if not weight:continue
            value,radial=self._values(r,False,weight)
            if self.cutoff_mode!='none':
                edge,edge_force=self._values(self.cutoff,False,weight);value=Fraction(value)-Fraction(edge)
                if self.cutoff_mode=='force_shift':value+=(Fraction(r)-Fraction(self.cutoff))*Fraction(edge_force);radial=Fraction(radial)-Fraction(edge_force)
            if not r and radial:raise ValueError('shifted soft-core force is undefined at overlapping centers')
            energy+=Fraction(value);addition=tuple(Fraction(radial)*Fraction(float(v))/Fraction(r) if r else Fraction(0) for v in delta)
            if i!=j:
                for k,v in enumerate(addition):forces[i][k]+=v;forces[j][k]-=v
            if tally is not None:
                for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):work[k]+=Fraction(float(delta[a]))*addition[b]
        if tally is not None:
            for k,v in enumerate(work):tally[k]+=_finite(v)
        return Evaluation(_finite(energy),tuple(tuple(_finite(v) for v in row) for row in forces))

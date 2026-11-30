"""Normalized Mie powers and typed source-compatible mixing."""

from dataclasses import dataclass,field
from itertools import combinations_with_replacement
from math import exp,expm1,isfinite,log,log1p

from .core import particle_type
from .interactions import _number,_RadialPair
from .potentials import _VirialPotential,_mix_distance,_geometric_mean


@dataclass(frozen=True)
class Mie(_RadialPair):
    """C*epsilon*((sigma/r)**repulsive-(sigma/r)**attractive).

    C fixes the unshifted well depth to epsilon. Close exponents use
    expm1 rather than cancellation between two divergent coefficients.
    """
    epsilon: float = 1.
    sigma: float = 1.
    repulsive: float = 12.
    attractive: float = 6.
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate()
        _number(self.epsilon,'Mie well depth',nonnegative=True)
        for name in ('sigma','repulsive','attractive'):_number(getattr(self,name),'Mie '+name,positive=True)
        if self.repulsive<=self.attractive:raise ValueError('Mie repulsive exponent must exceed attractive exponent')

    def radial(self,r):
        if not self.epsilon:return 0.,0.
        if r<=0.:raise ValueError('active Mie centers overlap')
        difference=self.repulsive-self.attractive;ratio=difference/self.attractive
        # log(n/m)/(n/m-1) tends to one when the powers become equal.
        normalization=log1p(ratio)/ratio if isfinite(ratio) else 0.
        logarithm=log(self.sigma)-log(r);argument=difference*logarithm
        try:
            relative=expm1(argument)/argument if argument else 1.
            factor=self.epsilon*self.repulsive*exp(normalization+self.attractive*logarithm)
            energy=factor*logarithm*relative
            force=factor/r*(exp(argument)+self.attractive*logarithm*relative)
        except OverflowError as exc:raise ValueError('Mie energy or force exceeds the finite range') from exc
        if not isfinite(energy) or not isfinite(force):raise ValueError('Mie energy or force exceeds the finite range')
        return energy,force


@dataclass(frozen=True)
class MieMixture(_VirialPotential):
    """Rows (i,j,epsilon,sigma,repulsive,attractive,cutoff).

    Missing unlike pairs mix epsilon as an energy and both powers,
    sigma and cutoff as distances, following source mie/cut.
    """
    coefficients: tuple
    mix: str = 'geometric'
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    _table: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .radial_mixture import RadialMixture
        if self.mix not in ('geometric','arithmetic','sixthpower'):
            raise ValueError('Mie mixing must be geometric, arithmetic or sixthpower')
        explicit={}
        for row in self.coefficients:
            if len(row)!=7:raise ValueError('Mie coefficients need two types, epsilon, sigma, two powers and cutoff')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in explicit:raise ValueError('duplicate Mie type pair')
            pair=Mie(*row[2:],cutoff_mode=self.cutoff_mode)
            explicit[key]=pair
        labels=sorted({i for key in explicit for i in key})
        if not labels or any((i,i) not in explicit for i in labels):raise ValueError('each Mie type requires like-pair coefficients')
        pairs=[]
        for a,b in combinations_with_replacement(labels,2):
            pair=explicit.get((a,b))
            if pair is None:
                first,second=explicit[a,a],explicit[b,b]
                epsilon=_geometric_mean(first.epsilon,second.epsilon)
                if self.mix=='sixthpower':
                    ratio=(min(first.sigma,second.sigma)/max(first.sigma,second.sigma))**3
                    epsilon*=2*ratio/(1+ratio*ratio)
                values=[_mix_distance(getattr(first,f),getattr(second,f),self.mix)
                    for f in ('sigma','repulsive','attractive','cutoff')]
                pair=Mie(epsilon,*values,cutoff_mode=self.cutoff_mode)
            pairs.append((a,b,pair))
        table=RadialMixture(pairs,search=self.search,special_bonds=self.special_bonds)
        rows=tuple((*key,p.epsilon,p.sigma,p.repulsive,p.attractive,p.cutoff) for key,p in sorted(explicit.items()))
        object.__setattr__(self,'coefficients',rows)
        object.__setattr__(self,'_table',table);object.__setattr__(self,'cutoff',table.cutoff)

    def _evaluate(self,state,tally):return self._table._evaluate(state,tally)

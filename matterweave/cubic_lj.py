"""Lennard-Jones cores with the Holian-Ravelo cubic attractive continuation."""

from dataclasses import dataclass,field
from itertools import combinations_with_replacement
from math import exp,isfinite,log,log1p

from .core import particle_type
from .interactions import _number,_RadialPair
from .potentials import _VirialPotential,_geometric_mean,_mix_distance


_RMIN=1.1224620483093730
_SPLICE=1.1086834179687215
_CUTOFF=1.5475372709146737


@dataclass(frozen=True)
class CubicLennardJones(_RadialPair):
    """LJ through its inflection point; C2 splice, zero cutoff energy/force."""
    epsilon: float = 1.
    sigma: float = 1.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    splice: float = field(init=False)

    def __post_init__(self):
        _number(self.epsilon,'cubic LJ well depth',nonnegative=True)
        _number(self.sigma,'cubic LJ sigma',positive=True)
        rmin=self.sigma*_RMIN
        object.__setattr__(self,'splice',rmin*_SPLICE);object.__setattr__(self,'cutoff',rmin*_CUTOFF)
        self._validate()
        if self.splice<=0. or self.cutoff<=self.splice:raise ValueError('cubic LJ switching interval must be positive and finite')

    def radial(self,r):
        if r<0.:raise ValueError('cubic LJ distance must be nonnegative')
        if not self.epsilon or r>=self.cutoff:return 0.,0.
        if not r:raise ValueError('cubic LJ particles overlap')
        try:
            if r<=self.splice:
                sixth=(self.sigma/r)**6
                energy=4*self.epsilon*sixth*(sixth-1.)
                force=24*self.epsilon*sixth*(2*sixth-1.)/r
            else:
                sixth=(self.sigma/self.splice)**6
                slope=24*self.epsilon*sixth*(1.-2*sixth)/self.splice
                width=self.cutoff-self.splice;q=self.cutoff-r;t=q/width
                # Factoring at the double cutoff root retains small energies
                # and forces without cancellation of three finite terms.
                energy=-slope*q*t*(1.-t/3.)
                force=-slope*t*(2.-t)
        except OverflowError as exc:raise ValueError('cubic LJ energy or force exceeds the finite range') from exc
        if not isfinite(energy) or not isfinite(force):raise ValueError('cubic LJ energy or force exceeds the finite range')
        return energy,force


@dataclass(frozen=True)
class CubicLennardJonesMixture(_VirialPotential):
    """Rows (i,j,epsilon,sigma), with the source LJ mixing conventions."""
    coefficients: tuple
    mix: str = 'geometric'
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    _table: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .radial_mixture import RadialMixture
        if self.mix not in ('geometric','arithmetic','sixthpower'):raise ValueError('cubic LJ mixing must be geometric, arithmetic or sixthpower')
        explicit={}
        for row in self.coefficients:
            if len(row)!=4:raise ValueError('cubic LJ rows require two types, epsilon and sigma')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in explicit:raise ValueError('duplicate cubic LJ type pair')
            explicit[key]=CubicLennardJones(*row[2:],cutoff_mode=self.cutoff_mode)
        labels=sorted({i for key in explicit for i in key})
        if not labels or any((i,i) not in explicit for i in labels):raise ValueError('each cubic LJ type requires like-pair coefficients')
        pairs=[]
        for a,b in combinations_with_replacement(labels,2):
            child=explicit.get((a,b))
            if child is None:
                first,second=explicit[a,a],explicit[b,b]
                epsilon=_geometric_mean(first.epsilon,second.epsilon)
                if self.mix=='sixthpower' and epsilon:
                    ratio=min(first.sigma,second.sigma)/max(first.sigma,second.sigma)
                    logarithm=log(min(first.sigma,second.sigma))-log(max(first.sigma,second.sigma))
                    epsilon=exp(.5*log(first.epsilon)+.5*log(second.epsilon)+log(2.)+3*logarithm-log1p(ratio**6))
                child=CubicLennardJones(epsilon,_mix_distance(first.sigma,second.sigma,self.mix),cutoff_mode=self.cutoff_mode)
            pairs.append((a,b,child))
        table=RadialMixture(pairs,search=self.search,special_bonds=self.special_bonds)
        object.__setattr__(self,'coefficients',tuple((*key,p.epsilon,p.sigma) for key,p in sorted(explicit.items())))
        object.__setattr__(self,'_table',table);object.__setattr__(self,'cutoff',table.cutoff)

    def _evaluate(self,state,tally):return self._table._evaluate(state,tally)

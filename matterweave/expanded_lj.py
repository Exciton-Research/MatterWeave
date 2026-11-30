"""Radially expanded Lennard-Jones pairs with source type mixing."""

from dataclasses import dataclass,field
from itertools import combinations_with_replacement
from math import isfinite

from .core import particle_type
from .interactions import _number,_RadialPair
from .potentials import _VirialPotential,_geometric_mean,_mix_distance


@dataclass(frozen=True)
class ExpandedLennardJones(_RadialPair):
    """LJ in h=r-delta, truncated at center distance core_cutoff+delta."""
    epsilon: float = 1.
    sigma: float = 1.
    delta: float = .5
    core_cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)

    def __post_init__(self):
        _number(self.epsilon,'expanded LJ well depth',nonnegative=True)
        _number(self.sigma,'expanded LJ sigma',positive=True);_number(self.delta,'expanded LJ radial shift')
        _number(self.core_cutoff,'expanded LJ core cutoff',positive=True)
        object.__setattr__(self,'cutoff',self.core_cutoff+self.delta);self._validate()
        if self.cutoff<=self.delta:raise ValueError('expanded LJ outer cutoff must remain above its radial shift')

    def radial(self,r):
        if not self.epsilon:return 0.,0.
        h=r-self.delta
        if h<=0.:raise ValueError('expanded LJ center separation must exceed its radial shift')
        try:
            sixth=(self.sigma/h)**6
            energy=4*self.epsilon*sixth*(sixth-1.)
            force=24*self.epsilon*sixth*(2*sixth-1.)/h
        except OverflowError as exc:raise ValueError('expanded LJ energy or force exceeds the finite range') from exc
        if not isfinite(energy) or not isfinite(force):raise ValueError('expanded LJ energy or force exceeds the finite range')
        return energy,force


@dataclass(frozen=True)
class ExpandedLennardJonesMixture(_VirialPotential):
    """Rows (i,j,epsilon,sigma,delta,core_cutoff); delta mixes arithmetically."""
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
            raise ValueError('expanded LJ mixing must be geometric, arithmetic or sixthpower')
        explicit={}
        for row in self.coefficients:
            if len(row)!=6:raise ValueError('expanded LJ coefficients need two types, epsilon, sigma, shift and core cutoff')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in explicit:raise ValueError('duplicate expanded LJ type pair')
            explicit[key]=ExpandedLennardJones(*row[2:],cutoff_mode=self.cutoff_mode)
        labels=sorted({i for key in explicit for i in key})
        if not labels or any((i,i) not in explicit for i in labels):raise ValueError('each expanded LJ type requires like-pair coefficients')
        pairs=[]
        for a,b in combinations_with_replacement(labels,2):
            child=explicit.get((a,b))
            if child is None:
                first,second=explicit[a,a],explicit[b,b];epsilon=_geometric_mean(first.epsilon,second.epsilon)
                if self.mix=='sixthpower':
                    ratio=(min(first.sigma,second.sigma)/max(first.sigma,second.sigma))**3
                    epsilon*=2*ratio/(1+ratio*ratio)
                child=ExpandedLennardJones(epsilon,_mix_distance(first.sigma,second.sigma,self.mix),
                    .5*first.delta+.5*second.delta,_mix_distance(first.core_cutoff,second.core_cutoff,self.mix),
                    cutoff_mode=self.cutoff_mode)
            pairs.append((a,b,child))
        table=RadialMixture(pairs,search=self.search,special_bonds=self.special_bonds)
        object.__setattr__(self,'coefficients',tuple((*key,p.epsilon,p.sigma,p.delta,p.core_cutoff) for key,p in sorted(explicit.items())))
        object.__setattr__(self,'_table',table);object.__setattr__(self,'cutoff',table.cutoff)

    def _evaluate(self,state,tally):return self._table._evaluate(state,tally)

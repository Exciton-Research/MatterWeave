"""Cosine-squared adhesion with optional minimum-parameterized WCA cores."""

from dataclasses import dataclass,field
from itertools import combinations_with_replacement
from math import expm1,isfinite,log1p,pi,sin

from .core import particle_type
from .interactions import _number,_RadialPair
from .potentials import _VirialPotential


@dataclass(frozen=True)
class CosineSquaredPair(_RadialPair):
    """Flat well then cosine-squared tail, optionally with a WCA core."""
    epsilon: float = 1.
    sigma: float = 1.
    cutoff: float = 2.5
    wca: bool = False
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate();_number(self.epsilon,'cosine-squared strength');_number(self.sigma,'cosine-squared minimum',positive=True)
        if type(self.wca) is not bool:raise ValueError('cosine-squared wca must be a boolean')
        if self.cutoff<self.sigma or (self.cutoff==self.sigma and not self.wca):
            raise ValueError('cosine-squared cutoff must exceed sigma, or equal it with WCA')

    def radial(self,r):
        if r<0.:raise ValueError('cosine-squared distance must be nonnegative')
        if not self.epsilon or r>=self.cutoff:return 0.,0.
        try:
            if r<=self.sigma:
                if not self.wca:return -self.epsilon,0.
                if not r:raise ValueError('cosine-squared WCA cores overlap')
                difference=expm1(6*log1p((self.sigma-r)/r))
                energy=self.epsilon*(difference*difference-(0. if self.cutoff==self.sigma else 1.))
                force=12*self.epsilon*(difference+1.)*difference/r
            else:
                width=self.cutoff-self.sigma;edge=self.cutoff-r
                energy=-self.epsilon*sin(pi/2*(edge/width))**2
                # The smaller endpoint distance avoids cancellation at both
                # joins; sin(pi-x)=sin(x) supplies the identical derivative.
                angle=pi*(min(r-self.sigma,edge)/width)
                force=-self.epsilon*pi/(2*width)*sin(angle)
        except OverflowError as exc:raise ValueError('cosine-squared energy or force exceeds the finite range') from exc
        if not isfinite(energy) or not isfinite(force):raise ValueError('cosine-squared energy or force exceeds the finite range')
        return energy,force


@dataclass(frozen=True)
class CosineSquaredMixture(_VirialPotential):
    """Explicit rows (i,j,epsilon,sigma,cutoff[,wca]); no source mixing."""
    coefficients: tuple
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    _table: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .radial_mixture import RadialMixture
        explicit={}
        for row in self.coefficients:
            if len(row) not in (5,6):raise ValueError('cosine-squared rows require types, epsilon, sigma, cutoff and optional WCA flag')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in explicit:raise ValueError('duplicate cosine-squared type pair')
            explicit[key]=CosineSquaredPair(*row[2:],cutoff_mode=self.cutoff_mode)
        labels=sorted({i for key in explicit for i in key})
        if not labels or any(key not in explicit for key in combinations_with_replacement(labels,2)):
            raise ValueError('cosine-squared requires every type pair explicitly; mixing is unsupported')
        table=RadialMixture(tuple((*key,pair) for key,pair in sorted(explicit.items())),search=self.search,special_bonds=self.special_bonds)
        object.__setattr__(self,'coefficients',tuple((*key,p.epsilon,p.sigma,p.cutoff,p.wca) for key,p in sorted(explicit.items())))
        object.__setattr__(self,'_table',table);object.__setattr__(self,'cutoff',table.cutoff)

    def _evaluate(self,state,tally):return self._table._evaluate(state,tally)

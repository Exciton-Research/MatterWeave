"""Zero pair forces with explicit cutoff metadata and bounded neighbor observation."""

from dataclasses import dataclass,field
from fractions import Fraction
from itertools import combinations
from math import hypot,isfinite,ldexp,sqrt
from types import MappingProxyType
from typing import NamedTuple

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import _candidates,_check_box,_check_search
from .potentials import _VirialPotential
from .special_bonds import SpecialBonds,_pair_weight
from .structure import _positive_integer


def _root(value,power):
    exponent=(value.numerator.bit_length()-value.denominator.bit_length())//power;scaled=value/Fraction(1<<(power*exponent)) if exponent>=0 else value*(1<<(-power*exponent));mantissa=sqrt(float(scaled)) if power==2 else float(scaled)**(1./power)
    return ldexp(mantissa,exponent)


class ZeroPairNeighbor(NamedTuple):
    first: int
    second: int
    displacement: tuple
    distance: float
    cutoff: float
    lj_weight: float
    coul_weight: float


@dataclass(frozen=True)
class ZeroPair(_VirialPotential):
    """No pair forces; neighbors() observes the configured type cutoff graph."""
    cutoff: float
    coefficients: tuple = ()
    mix: str = 'geometric'
    full: bool = False
    special_bonds: object = None
    search: str = 'auto'
    max_atoms: int = 1000000
    max_pairs: int = 1000000
    _cutoffs: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        _number(self.cutoff,'zero pair cutoff',positive=True);_check_search(self.cutoff,self.search)
        if self.mix not in ('geometric','arithmetic','sixthpower'):raise ValueError('zero pair mixing must be geometric, arithmetic or sixthpower')
        if type(self.full) is not bool:raise ValueError('zero pair full requires a boolean')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):raise ValueError('zero pair requires a SpecialBonds graph')
        mapping={};rows=[]
        try:
            for row in self.coefficients:
                if len(row) not in (2,3):raise ValueError('zero pair coefficients require two types and optional cutoff')
                first,second=sorted((particle_type(row[0]),particle_type(row[1])));radius=self.cutoff if len(row)==2 else row[2];_number(radius,'zero type-pair cutoff',positive=True)
                if (first,second) in mapping:raise ValueError('duplicate zero type-pair cutoff')
                mapping[first,second]=float(radius);rows.append((first,second,float(radius)))
        except TypeError as exc:raise ValueError('zero pair coefficients require type-pair rows') from exc
        object.__setattr__(self,'coefficients',tuple(rows));object.__setattr__(self,'cutoff',float(self.cutoff));object.__setattr__(self,'_cutoffs',MappingProxyType(mapping));object.__setattr__(self,'max_atoms',_positive_integer(self.max_atoms,'max_atoms'));object.__setattr__(self,'max_pairs',_positive_integer(self.max_pairs,'max_pairs'))

    def cutoff_for(self,first,second):
        first,second=sorted((particle_type(first),particle_type(second)));value=self._cutoffs.get((first,second))
        if value is not None:return value
        a=Fraction(self._cutoffs.get((first,first),self.cutoff));b=Fraction(self._cutoffs.get((second,second),self.cutoff))
        if a==b:return float(a)
        if self.mix=='geometric':return _root(a*b,2)
        if self.mix=='arithmetic':return float((a+b)/2)
        return _root((a**6+b**6)/2,6)

    def _validate_state(self,state):
        if len(state.ids)>self.max_atoms:raise ValueError('zero pair owners exceed max_atoms')
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)

    def _evaluate(self,state,tally):
        self._validate_state(state);return Evaluation(0.,((0.,0.,0.),)*len(state.ids))

    def neighbors(self,state):
        self._validate_state(state);present=set(state.types);radius=max((self.cutoff,*(r for a,b,r in self.coefficients if a in present and b in present)));_check_box(state,radius);rows=[];cutoffs={}
        if state.cell and any(not isfinite(length/radius) for length in state.cell.lengths):candidates=combinations(range(len(state.ids)),2)
        elif not state.cell and any(not isfinite(x/radius) for row in state.positions for x in row):candidates=combinations(range(len(state.ids)),2)
        else:candidates=_candidates(state,radius,self.search)
        for i,j in candidates:
            delta=state.displacement(i,j);distance=hypot(*delta);key=(state.types[i],state.types[j])
            if key not in cutoffs:cutoffs[key]=self.cutoff_for(*key)
            cutoff=cutoffs[key]
            if not distance<cutoff:continue
            lj=_pair_weight(state,self.special_bonds,i,j,delta);coul=_pair_weight(state,self.special_bonds,i,j,delta,coul=True)
            if not lj and not coul:continue
            if len(rows)+(2 if self.full else 1)>self.max_pairs:raise ValueError('zero neighbor list exceeds max_pairs')
            rows.append(ZeroPairNeighbor(state.ids[i],state.ids[j],delta,distance,cutoff,lj,coul))
            if self.full:rows.append(ZeroPairNeighbor(state.ids[j],state.ids[i],tuple(-v for v in delta),distance,cutoff,lj,coul))
        return tuple(rows)

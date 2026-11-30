"""Surface-screened Yukawa interactions for finite spherical particles."""

from dataclasses import dataclass,field
from math import exp,expm1,isfinite,sqrt
from types import MappingProxyType

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight


@dataclass(frozen=True)
class YukawaColloid(_VirialPotential):
    """Rows (type1,type2,A,cutoff); E=A/kappa*exp(-kappa*(r-ri-rj)).

    Uses actual State.radii, including per-particle sizes. Pair coefficients
    are explicit; no mixing or surface charge/potential inference occurs.
    """
    coefficients: tuple
    kappa: float = 1.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)

    def __post_init__(self):
        _number(self.kappa,'surface screening kappa',positive=True)
        if self.cutoff_mode not in ('none','energy_shift','force_shift'):
            raise ValueError('surface screening cutoff_mode must be none, energy_shift or force_shift')
        if self.search not in ('auto','all','cell'):
            raise ValueError('surface screening search must be auto, all or cell')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('surface screening special_bonds requires a SpecialBonds topology')
        parameters={}
        for row in self.coefficients:
            if len(row)!=4:
                raise ValueError('surface screening rows require two types, A and cutoff')
            key=tuple(sorted(map(particle_type,row[:2])))
            A,cutoff=row[2:]
            _number(A,'surface screening amplitude')
            _number(cutoff,'surface screening cutoff',positive=True)
            if key in parameters:
                raise ValueError('duplicate surface screening pair coefficients')
            parameters[key]=float(A),float(cutoff)
        if not parameters:
            raise ValueError('surface screening requires explicit pair coefficients')
        rows=tuple((*key,*p) for key,p in sorted(parameters.items()))
        parameters.update({(b,a):p for (a,b),p in tuple(parameters.items())})
        object.__setattr__(self,'coefficients',rows)
        object.__setattr__(self,'_parameters',MappingProxyType(parameters))
        object.__setattr__(self,'cutoff',max(p[1] for p in parameters.values()))

    def _radial(self,A,cutoff,radius,radii):
        try:
            force=A*exp(-self.kappa*(radius-radii))
            if self.cutoff_mode=='none':
                return force/self.kappa,force
            gap=cutoff-radius
            d=self.kappa*gap
            if not isfinite(d):
                return force/self.kappa,force
            fraction=-expm1(-d)
            if self.cutoff_mode=='energy_shift':
                energy=(force*gap*(fraction/d if d else 1.) if d<.001 else force/self.kappa*fraction)
                return energy,force
            if d<.001:
                # 1-(1+d)*exp(-d), divided by d^2, without cancellation.
                factor=.5+d*(-1/3+d*(1/8+d*(-1/30+d/144)))
                energy=(force*d)*gap*factor
            else:
                energy=force/self.kappa*(fraction-d*exp(-d))
            return energy,force*fraction
        except OverflowError as exc:
            raise ValueError('surface screening energy or force exceeds the finite range') from exc

    def _evaluate(self,state,tally):
        if state.radii is None:
            raise ValueError('surface screening requires finite spherical particle radii')
        if self.special_bonds is not None:
            self.special_bonds._validate_ids(state.ids)
        present=set(state.types)
        if any((a,b) not in self._parameters for a in present for b in present):
            raise ValueError('surface screening requires explicit coefficients for every evaluated type pair')
        forces,energy=[[0.,0.,0.] for _ in state.ids],0.
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff,self.search):
            A,cutoff=self._parameters[state.types[i],state.types[j]]
            weight=_pair_weight(state,self.special_bonds,i,j,delta)
            if not weight or not A or squared>=cutoff*cutoff:
                continue
            if not squared:
                raise ValueError('surface screening force is undefined at overlapping centers')
            r=sqrt(squared)
            val,radial=self._radial(A,cutoff,r,state.radii[i]+state.radii[j])
            energy+=weight*val
            addition=tuple(weight*radial*x/r for x in delta)
            if i!=j:
                for axis,x in enumerate(addition):
                    forces[i][axis]+=x;forces[j][axis]-=x
            if tally is not None:
                _add_outer(tally,delta,addition)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):
            raise ValueError('surface screening energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))

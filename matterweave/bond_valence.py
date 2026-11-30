"""Conservative scalar and vector bond-valence site penalties."""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import fsum,hypot,isfinite,log
from numbers import Integral
from types import MappingProxyType

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs,image_pairs,_check_search
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_radial import _from_log,_log_ratio


@dataclass(frozen=True)
class _BondValence(_VirialPotential):
    coefficients: tuple
    cutoff: float = 3.
    power: float = 2.
    images: bool = False
    search: str = 'auto'
    max_images: int = 100000

    def __post_init__(self):
        _number(self.cutoff,'bond-valence cutoff',positive=True);_number(self.power,'bond-valence power')
        if self.power!=2.:raise ValueError('bond-valence energy is quadratic; power must be two')
        if type(self.images) is not bool:raise ValueError('bond-valence images must be true or false')
        if isinstance(self.max_images,bool) or not isinstance(self.max_images,Integral) or self.max_images<=0:raise ValueError('bond-valence max_images must be a positive integer')
        object.__setattr__(self,'max_images',int(self.max_images))
        _check_search(self.cutoff,self.search);params={}
        for row in self.coefficients:
            if len(row) not in (6,7):raise ValueError('bond-valence rows require two types, r0, alpha, penalty, target and optional cutoff')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in params:raise ValueError('duplicate bond-valence type pair')
            r0,alpha,penalty,target=row[2:6];cutoff=row[6] if len(row)==7 else self.cutoff
            for name,value in (('r0',r0),('alpha',alpha),('target',target)):_number(value,'bond-valence '+name,nonnegative=True)
            _number(penalty,'bond-valence penalty');_number(cutoff,'bond-valence pair cutoff',positive=True)
            params[key]=tuple(map(float,(r0,alpha,penalty,target,cutoff)))
        types=sorted({i for key in params for i in key})
        if not types or any(key not in params for key in combinations_with_replacement(types,2)):
            raise ValueError('bond-valence requires explicit coefficients for every type pair')
        object.__setattr__(self,'coefficients',tuple((*key,*values) for key,values in sorted(params.items())))
        params.update({(b,a):values for (a,b),values in tuple(params.items())})
        object.__setattr__(self,'_parameters',MappingProxyType(params));object.__setattr__(self,'cutoff',float(self.cutoff));object.__setattr__(self,'power',2.)
        object.__setattr__(self,'_search_cutoff',max(values[-1] for values in params.values()))

    def valences(self,state):
        """Scalar sums or vector sums, in primary particle order."""
        return self._compute(state,None)[1]

    def atomic_energies(self,state):return self._compute(state,None)[2]

    def _evaluate(self,state,tally):return self._compute(state,tally)[0]

    def _compute(self,state,tally):
        try:sites=tuple(self._parameters[t,t][2:4] for t in state.types)
        except KeyError as exc:raise ValueError('particle type is absent from bond-valence coefficients') from exc
        n=len(state.ids);forces=[[0.,0.,0.] for _ in state.ids];sums=[[[] for _ in range(3 if self._vector else 1)] for _ in state.ids];edges=[]
        active=lambda values:(values[0]>0. or (self._vector and values[1]==0.)) and (self._vector or values[1]!=0.)
        complete=self.images or getattr(state,'_sum_periodic_images',False)
        pairs=image_pairs(state,self._search_cutoff,limit=min(self.max_images,getattr(state,'_image_limit',self.max_images))) if complete else neighbor_pairs(state,self._search_cutoff,self.search)
        if not any(active(values) for values in self._parameters.values()):pairs=()
        for i,j,delta,squared in pairs:
            values=self._parameters[state.types[i],state.types[j]];r0,alpha,penalty,target,cutoff=values
            if not active(values):continue
            r=hypot(*delta)
            if r>=cutoff:continue
            if not r:raise ValueError('active bond-valence sites overlap')
            v=_from_log(1,alpha*_log_ratio(r0,r)) if alpha else 1.
            direction=tuple(d/r for d in delta);edges.append((i,j,delta,r,direction,v,alpha))
            if self._vector:
                for axis,d in enumerate(direction):sums[i][axis].append(v*d);sums[j][axis].append(-v*d)
            else:sums[i][0].append(v);sums[j][0].append(v)
        descriptors=tuple(tuple(fsum(axis) for axis in row) for row in sums);energies=[];gradients=[]
        for descriptor,(penalty,target) in zip(descriptors,sites):
            residual=fsum(v*v for v in descriptor)-target*target if self._vector else descriptor[0]-target
            energies.append(penalty*residual*residual)
            gradients.append(tuple(4*penalty*residual*v for v in descriptor) if self._vector else 2*penalty*residual)
        for i,j,delta,r,direction,v,alpha in edges:
            if self._vector:
                difference=tuple(a-b for a,b in zip(gradients[i],gradients[j]));projection=fsum(a*b for a,b in zip(difference,direction))
                addition=tuple((v/r)*((alpha+1)*projection*d-g) for d,g in zip(direction,difference))
            else:
                force=(gradients[i]+gradients[j])*alpha*v/r;addition=tuple(force*d for d in direction)
            if i!=j:
                for axis,value in enumerate(addition):forces[i][axis]+=value;forces[j][axis]-=value
            if tally is not None:_add_outer(tally,delta,addition)
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('bond-valence energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces))),descriptors if self._vector else tuple(row[0] for row in descriptors),tuple(energies)


class BondValence(_BondValence):
    """Quadratic penalty S*(sum_j (r0/r)^alpha - target)^2 per site.

    Rows (i,j,r0,alpha,S,target[,cutoff]); S and target apply to diagonal
    rows only. Scalar alpha zero disables that pair, following the source.
    """
    _vector=False


class BondValenceVector(_BondValence):
    """Quadratic penalty D*(|sum_j (r0/r)^alpha*n_ij|^2-target^2)^2.

    Rows (i,j,r0,alpha,D,target[,cutoff]); D and target apply to diagonal
    rows only. Vector alpha zero gives a unit directional contribution.
    """
    _vector=True

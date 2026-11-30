"""Lennard-Jones diameters and cutoff distances from live spherical radii."""

from dataclasses import dataclass
from itertools import combinations
from math import fsum,hypot,isfinite,log
from types import MappingProxyType

from .core import Evaluation,particle_type
from .gromacs import _power
from .interactions import _number
from .mdf_pairs import _raw
from .neighbors import neighbor_pairs,_check_search,_check_box
from .potentials import _VirialPotential,_geometric_mean,_mix_distance
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight
from .special_radial import _signed_plus,_from_log,_log_ratio,_log_abs_expm1


class _SphereLJ(_VirialPotential):
    def _validate(self):
        _number(self.cutoff_ratio,'sphere LJ cutoff ratio',positive=True)
        if self.mix not in ('geometric','arithmetic'):raise ValueError('sphere LJ mixing must be geometric or arithmetic')
        if self.cutoff_mode not in ('none','energy_shift','force_shift'):raise ValueError('sphere LJ cutoff mode must be none, energy_shift or force_shift')
        _check_search(self.cutoff_ratio,self.search)
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):raise ValueError('sphere LJ weights require a SpecialBonds topology')
        object.__setattr__(self,'cutoff_ratio',float(self.cutoff_ratio))

    def _parameters_for(self,first,second):
        if hasattr(self,'_parameters'):
            try:return self._parameters[particle_type(first),particle_type(second)]
            except KeyError as exc:raise ValueError('sphere LJ particle type is absent from its coefficients') from exc
        particle_type(first);particle_type(second)
        return self.epsilon,self.cutoff_ratio

    def _sigma(self,first,second):return 2*_mix_distance(first,second,self.mix)

    def radial(self,r,first_radius,second_radius,first=1,second=1):
        """Actual shifted pair energy and outward radial force for live radii."""
        _number(r,'sphere LJ center distance',nonnegative=True)
        _number(first_radius,'sphere LJ first radius',nonnegative=True);_number(second_radius,'sphere LJ second radius',nonnegative=True)
        epsilon,ratio=self._parameters_for(first,second);sigma=self._sigma(first_radius,second_radius)
        if not epsilon or not sigma:return 0.,0.
        cutoff=ratio*sigma
        if not isfinite(cutoff):raise ValueError('sphere LJ physical cutoff exceeds the finite range')
        if r>=cutoff:return 0.,0.
        if not r:raise ValueError('active sphere LJ centers overlap')
        if self.cutoff_mode=='none':energy,force=_raw('lj',(epsilon,sigma),r)
        elif self.cutoff_mode=='energy_shift':
            # x^2-x-y^2+y = (x-y)*(x+y-1), with x=(sigma/r)^6.
            # This retains the LJ zero crossing as well as a tiny cutoff tail.
            t=6*_log_ratio(sigma,r);edge=6*_log_ratio(sigma,cutoff)
            sign,magnitude=_log_abs_expm1(t);second=_signed_plus(sign,magnitude,1,edge)
            difference=edge+_log_abs_expm1(6*_log_ratio(cutoff,r))[1]
            energy=(second[0],log(4.)+log(epsilon)+difference+second[1]);_,force=_raw('lj',(epsilon,sigma),r)
        else:
            base=log(4.)+log(epsilon);relative=_log_ratio(sigma,cutoff)
            e12,f12=_power(12,r,cutoff,cutoff,base+12*relative,self.cutoff_mode=='force_shift');e6,f6=_power(6,r,cutoff,cutoff,base+6*relative,self.cutoff_mode=='force_shift')
            energy=_signed_plus(1,e12,-1,e6);force=_signed_plus(1,f12,-1,f6)
        return _from_log(*energy),_from_log(*force)

    def interaction_cutoff(self,state):
        """Maximum physical cutoff, recomputed from the current radii."""
        if state.radii is None:raise ValueError('sphere LJ requires actual spherical particle radii')
        radii={}
        for t,r in zip(state.types,state.radii):radii[t]=max(r,radii.get(t,0.))
        bound=max((ratio*self._sigma(radii[a],radii[b]) for a in radii for b in radii
            for epsilon,ratio in (self._parameters_for(a,b),) if epsilon),default=0.)
        _number(bound,'sphere LJ physical neighbor cutoff',nonnegative=True)
        return bound

    def _evaluate(self,state,tally):
        bound=self.interaction_cutoff(state);forces=[[0.,0.,0.] for _ in state.ids];energies=[]
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        if not bound:return Evaluation(0.,tuple(map(tuple,forces)))
        if not getattr(state,'_sum_periodic_images',False) and not 0.<bound*bound<float('inf'):
            _check_box(state,bound)
            # Ordinary pair geometry remains meaningful even when a squared
            # cutoff underflows/overflows. The image enumerator has its own
            # explicit finite-square domain restriction.
            pairs=((i,j,state.displacement(i,j),None) for i,j in combinations(range(len(state.ids)),2))
        else:pairs=neighbor_pairs(state,bound,self.search)
        for i,j,delta,squared in pairs:
            weight=_pair_weight(state,self.special_bonds,i,j,delta)
            if not weight:continue
            r=hypot(*delta);energy,force=self.radial(r,state.radii[i],state.radii[j],state.types[i],state.types[j]);energies.append(weight*energy)
            if not force:continue
            addition=tuple(weight*force*(d/r) for d in delta)
            if i!=j:
                for axis,value in enumerate(addition):forces[i][axis]+=value;forces[j][axis]-=value
            if tally is not None:_add_outer(tally,delta,addition)
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('sphere LJ energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class SphereLennardJones(_SphereLJ):
    """Uniform epsilon; sigma is the mixed live diameter and cutoff=ratio*sigma."""
    epsilon: float = .3
    cutoff_ratio: float = 2.5
    mix: str = 'geometric'
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate();_number(self.epsilon,'sphere LJ epsilon',nonnegative=True);object.__setattr__(self,'epsilon',float(self.epsilon))


@dataclass(frozen=True)
class SphereLennardJonesMixture(_SphereLJ):
    """Rows (i,j,epsilon[,cutoff_ratio]); missing unlike rows mix like rows."""
    coefficients: tuple
    cutoff_ratio: float = 2.5
    mix: str = 'geometric'
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate();params={}
        for row in self.coefficients:
            if len(row) not in (3,4):raise ValueError('sphere LJ rows require two types, epsilon and optional cutoff ratio')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in params:raise ValueError('duplicate sphere LJ type pair')
            epsilon=row[2];ratio=row[3] if len(row)==4 else self.cutoff_ratio
            _number(epsilon,'sphere LJ epsilon',nonnegative=True);_number(ratio,'sphere LJ pair cutoff ratio',positive=True);params[key]=(float(epsilon),float(ratio))
        types=sorted({i for key in params for i in key})
        if not types or any((t,t) not in params for t in types):raise ValueError('sphere LJ mixing requires like coefficients for every type')
        object.__setattr__(self,'coefficients',tuple((*key,*values) for key,values in sorted(params.items())))
        for i in types:
            for j in types:
                if i>=j or (i,j) in params:continue
                ea,ca=params[i,i];eb,cb=params[j,j];params[i,j]=(_geometric_mean(ea,eb),_mix_distance(ca,cb,self.mix))
        params.update({(b,a):values for (a,b),values in tuple(params.items())})
        object.__setattr__(self,'_parameters',MappingProxyType(params))

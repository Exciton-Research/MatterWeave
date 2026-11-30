"""Typed Mei-Davenport-Fernando energy tapers for LJ, A/B and Buckingham pairs."""

from dataclasses import dataclass
from math import log,sqrt
from types import MappingProxyType

from .core import Evaluation,particle_type
from .gaussian_pairs import _mixed_height
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential,_mix_distance
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight
from .special_radial import _signed_plus,_from_log,_log_ratio,_log_abs_expm1


def _signed(coefficient,power=0.):
    return (1 if coefficient>0 else -1,log(abs(coefficient))+power) if coefficient else (0,float('-inf'))


def _scaled(term,coefficient):
    return (term[0],term[1]+log(coefficient)) if term[0] and coefficient else (0,float('-inf'))


def _raw(model,values,r):
    if not any(values[:1] if model=='lj' else (values[0],values[-1])):return (0,float('-inf')),(0,float('-inf'))
    _number(r,'MDF pair distance',positive=True);lr=log(r)
    if model=='lj':
        epsilon,sigma=values
        t=6*_log_ratio(sigma,r);base=log(epsilon)+t
        se,le=_log_abs_expm1(t);sf,lf=_log_abs_expm1(t+log(2.))
        return (se,log(4.)+base+le),(sf,log(24.)+base+lf-lr)
    elif model=='lennard':
        a,b=values;repulsive=_signed(a,-12*lr);attractive=_signed(-b,-6*lr)
        first,second=_scaled(repulsive,12.),_scaled(attractive,6.)
    else:
        a,rho,c=values;repulsive=_signed(a,-r/rho);attractive=_signed(-c,-6*lr)
        first=(repulsive[0],repulsive[1]-log(rho)+lr) if repulsive[0] else repulsive
        second=_scaled(attractive,6.)
    energy=_signed_plus(*repulsive,*attractive);force=_signed_plus(*first,*second)
    return energy,(force[0],force[1]-lr)


@dataclass(frozen=True)
class MDFPairs(_VirialPotential):
    """Rows (i,j,parameters[,inner,cutoff]); model lj, lennard or buck.

    LJ missing unlike rows mix from like epsilon/sigma and both cutoffs.
    A/B and Buckingham require explicit active pairs. Energy is U*S and
    radial force F*S-U*S', with the same complete cell derivative.
    """
    coefficients: tuple
    model: str = 'lj'
    inner: float = 1.5
    cutoff: float = 3.
    mix: str = 'geometric'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        if self.model not in ('lj','lennard','buck'):raise ValueError('MDF model must be lj, lennard or buck')
        if self.mix not in ('geometric','arithmetic','sixthpower'):raise ValueError('MDF mixing must be geometric, arithmetic or sixthpower')
        if self.model!='lj' and self.mix!='geometric':raise ValueError('only LJ MDF supports coefficient mixing')
        if self.search not in ('auto','all','cell'):raise ValueError('MDF search must be auto, all or cell')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):raise ValueError('MDF special_bonds requires a SpecialBonds topology')
        _number(self.inner,'MDF inner cutoff',nonnegative=True);_number(self.cutoff,'MDF outer cutoff',positive=True)
        if self.inner>self.cutoff:raise ValueError('MDF inner cutoff must not exceed outer cutoff')
        object.__setattr__(self,'inner',float(self.inner));object.__setattr__(self,'cutoff',float(self.cutoff));count=3 if self.model=='buck' else 2;params={}
        for row in self.coefficients:
            if len(row) not in (count+2,count+4):raise ValueError('MDF coefficients require two types, model parameters and optional inner/outer cutoffs')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in params:raise ValueError('duplicate MDF type pair')
            raw=row[2:2+count]
            for i,value in enumerate(raw):_number(value,'MDF coefficient',positive=(i==1 and self.model in ('lj','buck')),nonnegative=(i==0 and self.model=='lj'))
            lower,upper=row[-2:] if len(row)==count+4 else (self.inner,self.cutoff)
            _number(lower,'MDF pair inner cutoff',nonnegative=True);_number(upper,'MDF pair outer cutoff',positive=True)
            if lower>upper:raise ValueError('MDF pair inner cutoff must not exceed outer cutoff')
            params[key]=tuple(map(float,(*raw,lower,upper)))
        if not params:raise ValueError('MDF pairs require coefficients')
        normalized=tuple((*key,*values) for key,values in sorted(params.items()));types=sorted({i for key in params for i in key})
        if self.model=='lj':
            if any((i,i) not in params for i in types):raise ValueError('LJ MDF mixing requires like coefficients for every type')
            for i in types:
                for j in types:
                    if i>=j or (i,j) in params:continue
                    ea,sa,ia,ca=params[i,i];eb,sb,ib,cb=params[j,j]
                    params[i,j]=(_mixed_height(ea,eb,sa,sb,self.mix),_mix_distance(sa,sb,self.mix),_mix_distance(ia,ib,self.mix),_mix_distance(ca,cb,self.mix))
        params.update({(b,a):values for (a,b),values in tuple(params.items())})
        object.__setattr__(self,'coefficients',normalized);object.__setattr__(self,'_parameters',MappingProxyType(params));object.__setattr__(self,'_search_cutoff',max(v[-1] for v in params.values()))

    def _pair_radial(self,r,values):
        lower,upper=values[-2:]
        if r>=upper:return 0.,0.
        energy,force=_raw(self.model,values[:-2],r)
        if r>lower:
            span=upper-lower;x=(r-lower)/span;tail=(upper-r)/span
            # Factor the outer distance directly, preserving a tiny nonzero
            # taper when 1-x has rounded to zero at the last interior float.
            ls=3*log(tail)+log(1+3*x+6*x*x);minus_derivative=log(30.)+2*log(x)+2*log(tail)-log(span)
            force=_signed_plus(force[0],force[1]+ls,energy[0],energy[1]+minus_derivative)
            energy=(energy[0],energy[1]+ls)
        return _from_log(*energy),_from_log(*force)

    def radial(self,r,first=1,second=1):
        _number(r,'MDF pair distance',nonnegative=True);key=(particle_type(first),particle_type(second))
        if key not in self._parameters:raise ValueError('MDF pairs require explicit coefficients for this type pair')
        return self._pair_radial(float(r),self._parameters[key])

    def _evaluate(self,state,tally):
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        present=set(state.types)
        if any((a,b) not in self._parameters for a in present for b in present):raise ValueError('MDF pairs require coefficients for every evaluated type pair')
        forces=[[0.,0.,0.] for _ in state.ids];energy=0.
        for i,j,delta,squared in neighbor_pairs(state,self._search_cutoff,self.search):
            weight=_pair_weight(state,self.special_bonds,i,j,delta)
            if not weight:continue
            values=self._parameters[state.types[i],state.types[j]];r=sqrt(squared)
            value,radial=self._pair_radial(r,values)
            if not r and radial:raise ValueError('MDF force is undefined at overlapping centers')
            energy+=weight*value;addition=tuple(weight*radial*x/r if r else 0. for x in delta)
            if i!=j:
                for axis,x in enumerate(addition):forces[i][axis]+=x;forces[j][axis]-=x
            if tally is not None:_add_outer(tally,delta,addition)
        return Evaluation(energy,tuple(map(tuple,forces)))

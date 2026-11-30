"""YAFF cubic-switched LJ/MM3 pairs with Gaussian charge Ewald sums."""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import erfc,exp,fsum,hypot,isfinite,log,pi,sqrt
from numbers import Integral
from types import MappingProxyType

from .core import Evaluation,particle_type
from .interactions import _number
from .mie import Mie
from .mofff import MOFFFPairs,_gaussian,_signed_exp
from .neighbors import neighbor_pairs,_check_search
from .potentials import _VirialPotential,_mix_distance,_geometric_mean
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight


def _switch3(r,cutoff,width):
    if not width or r<=cutoff-width:return 1.,0.
    if r>=cutoff:return 0.,0.
    x=(cutoff-r)/width
    return x*x*(3-2*x),-6*x*(1-x)/width


def _erfc_pair(alpha,r):
    x=alpha*r;value=erfc(x)
    return value,value+(2/sqrt(pi)*x*exp(-x*x) if x<27 else 0.)


def _mm3(epsilon,sigma,r):
    if not epsilon:return 0.,0.
    if not r:raise ValueError('active MM3 nonbonded centers overlap')
    try:
        radius=2*sigma;scaled=r/radius;inverse=log(radius)-log(r)
        attraction=_signed_exp(epsilon,log(2.25)+6*inverse)
        repulsion=_signed_exp(epsilon,log(1.84e5)-12*scaled)
        attractive_force=_signed_exp(epsilon,log(13.5)+6*inverse-log(r))
        repulsive_force=_signed_exp(epsilon,log(1.84e5)+log(12.)-log(radius)-12*scaled)
        result=repulsion-attraction,repulsive_force-attractive_force
    except (OverflowError,ZeroDivisionError) as exc:raise ValueError('MM3 nonbonded energy or force exceeds the finite range') from exc
    if not all(map(isfinite,result)):raise ValueError('MM3 nonbonded energy or force exceeds the finite range')
    return result


@dataclass(frozen=True)
class YAFFPairs(_VirialPotential):
    """Rows (type_i,type_j,epsilon,sigma,gamma[,vdw_cutoff]).

    Like-pair gamma values are per-type Gaussian radii. Unlike gamma is
    retained as file metadata; the source kernel derives width from likes.
    MM3 sigma is half the pair vdW radius, including on diagonal rows.
    """
    coefficients: tuple
    model: str = 'lj'
    cutoff: float = 3.
    width: float = .5
    coulomb_cutoff: object = None
    mix: str = 'geometric'
    energy_shift: bool = False
    alpha: float = .5
    kmax: int = 9
    dielectric: float = 1.
    neutralizing_background: bool = False
    search: str = 'auto'
    special_bonds: object = None
    uses_charges = True

    # Both families use the same point-KSpace reciprocal/self/background
    # convention, with their own finite Gaussian real-space replacements.
    _reciprocal=MOFFFPairs._reciprocal

    def __post_init__(self):
        _number(self.cutoff,'YAFF cutoff',positive=True);_number(self.width,'YAFF switch width',nonnegative=True)
        radius=self.cutoff if self.coulomb_cutoff is None else self.coulomb_cutoff
        _number(radius,'YAFF Coulomb cutoff',positive=True)
        if self.model not in ('lj','mm3'):raise ValueError('YAFF model must be lj or mm3')
        if self.mix not in ('geometric','arithmetic','sixthpower'):raise ValueError('YAFF mixing must be geometric, arithmetic or sixthpower')
        if type(self.energy_shift) is not bool:raise ValueError('energy_shift must be a boolean')
        _number(self.alpha,'YAFF Ewald splitting',positive=True);_number(self.dielectric,'dielectric',positive=True)
        if isinstance(self.kmax,bool) or not isinstance(self.kmax,Integral) or self.kmax<1:raise ValueError('kmax must be a positive integer')
        if type(self.neutralizing_background) is not bool:raise ValueError('neutralizing_background must be a boolean')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):raise ValueError('YAFF molecular weights require a SpecialBonds topology')
        for name in ('cutoff','width','alpha','dielectric'):object.__setattr__(self,name,float(getattr(self,name)))
        explicit={};normalized=[]
        for row in self.coefficients:
            if len(row) not in (5,6):raise ValueError('YAFF coefficients require two types, epsilon, sigma, gamma and optional cutoff')
            a,b=sorted(map(particle_type,row[:2]));epsilon,sigma,gamma=row[2:5];cut=row[5] if len(row)==6 else self.cutoff
            if (a,b) in explicit:raise ValueError('duplicate YAFF type pair')
            _number(epsilon,'YAFF epsilon',nonnegative=True);_number(sigma,'YAFF sigma',positive=True);_number(gamma,'YAFF Gaussian radius',nonnegative=True);_number(cut,'YAFF pair cutoff',positive=True)
            if self.model=='mm3' and not isfinite(2*sigma):raise ValueError('MM3 doubled radius exceeds the finite range')
            explicit[a,b]=tuple(map(float,(epsilon,sigma,gamma,cut)));normalized.append((a,b,*explicit[a,b]))
        labels=sorted({a for key in explicit for a in key})
        if not labels or any((a,a) not in explicit for a in labels):raise ValueError('YAFF requires like-pair coefficients for each type')
        parameters={}
        for a,b in combinations_with_replacement(labels,2):
            first,second=explicit[a,a],explicit[b,b];values=explicit.get((a,b))
            if values is None:
                epsilon=_geometric_mean(first[0],second[0])
                if self.model=='lj' and self.mix=='sixthpower':
                    ratio=(min(first[1],second[1])/max(first[1],second[1]))**3;epsilon*=2*ratio/(1+ratio*ratio)
                sigma=(.5*first[1]+.5*second[1]) if self.model=='mm3' else _mix_distance(first[1],second[1],self.mix)
                cut=_mix_distance(first[3],second[3],self.mix)
            else:epsilon,sigma,_,cut=values
            ga,gb=first[2],second[2];scale=max(ga,gb)
            inverse=(1/scale)/hypot(ga/scale,gb/scale) if scale else 0.
            if not isfinite(inverse):raise ValueError('YAFF Gaussian inverse radius exceeds the finite range')
            child=Mie(epsilon,sigma,12.,6.,cut) if self.model=='lj' else None
            parameters[a,b]=parameters[b,a]=(epsilon,sigma,inverse,cut,child)
        search_cut=max(float(radius),max(row[3] for row in parameters.values()));_check_search(search_cut,self.search)
        if not 0<search_cut*search_cut<float('inf'):raise ValueError('YAFF cutoff squared exceeds the finite range')
        object.__setattr__(self,'coefficients',tuple(sorted(normalized)));object.__setattr__(self,'coulomb_cutoff',float(radius));object.__setattr__(self,'kmax',int(self.kmax))
        object.__setattr__(self,'_parameters',MappingProxyType(parameters));object.__setattr__(self,'_search_cutoff',search_cut)

    def _vdw(self,parameters,r):
        epsilon,sigma,inverse,cut,child=parameters
        if not epsilon or r>=cut:return 0.,0.
        value,force=child.radial(r) if child is not None else _mm3(epsilon,sigma,r)
        if self.energy_shift and not self.width:value-=(child.radial(cut) if child is not None else _mm3(epsilon,sigma,cut))[0]
        switch,slope=_switch3(r,cut,self.width)
        return value*switch,force*switch-value*slope

    def _charge(self,parameters,r,weight):
        _,_,inverse,cut,_=parameters;inside_real=r<self.coulomb_cutoff;inside_gauss=r<cut and inverse!=0
        if inside_real and inside_gauss:
            if r and min(inverse*r,self.alpha*r)>.5:
                ea,fa=_erfc_pair(self.alpha,r);eb,fb=_erfc_pair(inverse,r)
                return ((weight-1)+ea-weight*eb)/r,((weight-1)+fa-weight*fb)/r**2
            ga,fa=_gaussian(inverse,r);gb,fb=_gaussian(self.alpha,r)
            return weight*ga-gb,weight*fa-fb
        if inside_real:
            g,f=_gaussian(self.alpha,r)
            if not weight:return -g,-f
            if not r:raise ValueError('active YAFF point charges overlap')
            if self.alpha*r>.5:
                e,b=_erfc_pair(self.alpha,r)
                return ((weight-1)+e)/r,((weight-1)+b)/r**2
            return weight/r-g,weight/r**2-f
        if inside_gauss and weight:
            if not r:raise ValueError('YAFF Gaussian correction requires a positive distance outside the real cutoff')
            # erfc retains the tiny Gaussian tail when erf rounds to one.
            value,force=_erfc_pair(inverse,r)
            return -weight*value/r,-weight*force/r**2
        return 0.,0.

    def _evaluate(self,state,tally):
        present=set(state.types)
        if any((a,b) not in self._parameters for a in present for b in present):raise ValueError('particle type has no YAFF pair parameters')
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        forces=[[0.,0.,0.] for _ in state.ids];energies=[self._reciprocal(state,forces,tally)]
        for i,j,delta,squared in neighbor_pairs(state,self._search_cutoff,self.search):
            r=sqrt(squared);parameters=self._parameters[state.types[i],state.types[j]];energy=radial=0.
            weight=_pair_weight(state,self.special_bonds,i,j,delta)
            if weight:
                value,force=self._vdw(parameters,r);energy+=weight*value;radial+=weight*force
            charge=state.charges[i]*state.charges[j]/self.dielectric
            if charge:
                weight=_pair_weight(state,self.special_bonds,i,j,delta,coul=True);value,force=self._charge(parameters,r,weight)
                energy+=charge*value;radial+=charge*force
            if not r and radial:raise ValueError('YAFF radial force is undefined at overlapping centers')
            addition=tuple(radial*x/r if r else 0. for x in delta);energies.append(energy)
            if i!=j:
                for axis,v in enumerate(addition):forces[i][axis]+=v;forces[j][axis]-=v
            if tally is not None:_add_outer(tally,delta,addition)
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('YAFF energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))

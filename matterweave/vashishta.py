"""Screened Vashishta pair forces and complete three-body image environments."""

from dataclasses import dataclass
from itertools import combinations,product
from math import exp,expm1,fsum,hypot,isclose,isfinite,log
from numbers import Integral

from .core import Evaluation
from .covalent import _initialize_mixture,_mixture_records,_Mixture
from .covalent_images import _ActiveSites
from .interactions import _number
from .neighbors import neighbor_pairs,image_pairs,_check_search
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_radial import _signed_plus,_log_plus,_from_log,_log_ratio,_log_abs_expm1


_NEG_INF=-float('inf')


def _shifted_power(n,r,cutoff,amplitude,screen=0.):
    """Logs of positive force-shifted r^-n*exp(-r/screen).

    A zero screening length means no damping, following the source. The
    convex remainder is evaluated as two positive terms near the cutoff.
    """
    if r>=cutoff or (not n and not screen):return _NEG_INF,_NEG_INF
    ratio=_log_ratio(cutoff,r);gap=cutoff-r;v=gap/cutoff
    z=n*ratio+(gap/screen if screen else 0.)
    raw=amplitude-n*log(r)-(r/screen if screen else 0.)
    slope=_log_plus(log(n)-log(r) if n else _NEG_INF,-log(screen) if screen else _NEG_INF)
    # The discarded cutoff correction is smaller than roundoff here. This
    # also avoids subtracting huge damping exponents at widely spaced radii.
    if z>50:return raw,raw+slope
    edge=amplitude-n*log(cutoff)-(cutoff/screen if screen else 0.)
    if z<.5:
        term=.5;terms=[term]
        for k in range(3,40):term*=z/k;terms.append(term)
        first=2*log(z)+log(fsum(terms)) if z else _NEG_INF
    else:first=log(expm1(z)-z)
    if n:
        if v<.125:
            terms=[.5];term=.5
            for k in range(3,40):term*=v*(k-1)/k;terms.append(term)
            second=log(n)+2*log(v)+log(fsum(terms))
        else:second=log(n)+log(ratio-v)
    else:second=_NEG_INF
    energy=edge+_log_plus(first,second)
    b=log(cutoff)-log(screen) if screen else _NEG_INF
    constant=_log_plus(log(n) if n else _NEG_INF,b)
    one=constant+_log_abs_expm1(z)[1]
    two=log(n)+log(v)+ratio+z if n else _NEG_INF
    return energy,edge-log(cutoff)+_log_plus(one,two)


@dataclass(frozen=True)
class _Parameters:
    H: float
    eta: float
    zi: float
    zj: float
    lambda1: float
    D: float
    lambda4: float
    W: float
    rc: float
    B: float
    gamma: float
    r0: float
    C: float
    costheta: float

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            _number(getattr(self,name),'Vashishta '+name,nonnegative=name not in ('zi','zj','costheta'))
            object.__setattr__(self,name,float(getattr(self,name)))
        if not -1<=self.costheta<=1:raise ValueError('Vashishta ideal angle cosine must lie between minus one and one')

    @property
    def cutoff(self):return max(self.rc,self.r0)


@dataclass(frozen=True)
class Vashishta(_Mixture,_VirialPotential):
    """Element triplets plus H,eta,zi,zj,lambda1,D,lambda4,W,rc,B,gamma,r0,C,cos.

    The Coulomb conversion constant is explicit (one in native units).
    Pair radial terms are force shifted; distinct physical neighbor images
    form the three-body stars. NULL mappings use None or the string NULL.
    """
    records: tuple
    type_elements: tuple = ()
    coulomb_constant: float = 1.
    search: str = 'auto'
    max_images: int = 100000
    max_sites: int = 1000000
    max_terms: int = 10000000

    def __post_init__(self):
        _number(self.coulomb_constant,'Vashishta Coulomb constant',nonnegative=True);object.__setattr__(self,'coulomb_constant',float(self.coulomb_constant))
        for name in ('max_images','max_sites','max_terms'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,Integral) or value<=0:raise ValueError('Vashishta '+name+' must be a positive integer')
            object.__setattr__(self,name,int(value))
        object.__setattr__(self,'type_elements',tuple((t,None if e=='NULL' else e) for t,e in self.type_elements))
        _initialize_mixture(self,'vashishta',17,lambda key,row:_Parameters(*row[3:]))
        object.__setattr__(self,'type_elements',tuple((int(t),e) for t,e in self.type_elements))
        object.__setattr__(self,'records',tuple(tuple(row[:3])+tuple(map(float,row[3:])) for row in self.records))
        active=set(self._labels.values())-{None}
        for i,j,k in product(active,repeat=3):
            p,q=self._params[i,j,j],self._params[j,i,i]
            if any(getattr(p,name)!=getattr(q,name) for name in ('H','eta','lambda1','D','lambda4','W','rc')):
                raise ValueError('Vashishta pair coefficients must be symmetric')
            a,b=self._charge(p),self._charge(q)
            if a[0]!=b[0] or (a[0] and not isclose(a[1],b[1],rel_tol=1e-14,abs_tol=1e-14)):
                raise ValueError('Vashishta pair charge products must be symmetric')
            p,q=self._params[i,j,k],self._params[i,k,j]
            if any(getattr(p,name)!=getattr(q,name) for name in ('B','C','costheta')):
                raise ValueError('Vashishta angular coefficients must be symmetric under neighbor exchange')
        _check_search(self.cutoff or 1.,self.search)
        object.__setattr__(self,'_has_angles',any(p.B for p in self._params.values()))
        object.__setattr__(self,'_has_pairs',any((p.H and p.eta) or self._charge(p)[0] or p.D or p.W for key,p in self._params.items() if key[1]==key[2]))

    @classmethod
    def from_file(cls,path,*,type_elements=(),**kwargs):return cls(_mixture_records(path,17),type_elements,**kwargs)

    def _charge(self,p):
        if not p.zi or not p.zj or not self.coulomb_constant:return 0,_NEG_INF
        return (1 if (p.zi>0)==(p.zj>0) else -1),log(abs(p.zi))+log(abs(p.zj))+log(self.coulomb_constant)

    def _pair(self,p,r):
        if r>=p.rc or not p.rc:return 0.,0.
        charge=self._charge(p);terms=[]
        if p.H and p.eta:terms.append((1,p.eta,log(p.H),0.))
        if charge[0]:terms.append((charge[0],1.,charge[1],p.lambda1))
        if p.D:terms.append((-1,4.,log(p.D),p.lambda4))
        if p.W:terms.append((-1,6.,log(p.W),0.))
        if not terms:return 0.,0.
        if not r:raise ValueError('active Vashishta pair cores overlap')
        energy,force=(0,_NEG_INF),(0,_NEG_INF)
        for sign,n,amplitude,screen in terms:
            e,f=_shifted_power(n,r,p.rc,amplitude,screen);energy=_signed_plus(*energy,sign,e);force=_signed_plus(*force,sign,f)
        return _from_log(*energy),_from_log(*force)

    def pair_radial(self,r,first=1,second=1):
        """Force-shifted pair energy and outward radial force, without angles."""
        _number(r,'Vashishta pair distance',nonnegative=True)
        try:p=self._parameters(first,second,second)
        except KeyError as exc:raise ValueError('Vashishta pair types require active element mappings') from exc
        return self._pair(p,float(r))

    def _evaluate(self,state,tally):
        if any(t not in self._labels for t in state.types):raise ValueError('particle type has no Vashishta element mapping')
        active=tuple(i for i,t in enumerate(state.types) if t not in self._excluded_types)
        forces=[[0.,0.,0.] for _ in state.ids];energies=[];stars=[[] for _ in active]
        if not active or not self.cutoff or not (self._has_pairs or self._has_angles):return Evaluation(0.,tuple(map(tuple,forces)))
        labels=tuple(self._labels[state.types[i]] for i in active);subset=_ActiveSites(state,active);sites=len(active);count=0
        if sites>self.max_sites:raise ValueError('Vashishta neighbor stars exceed max_sites')
        unique=state.cell is None or all(not flag or height>2*self.cutoff for flag,height in zip(state.cell.periodic,state.cell.face_heights))
        complete=not unique or getattr(state,'_sum_periodic_images',False)
        if complete:pairs=image_pairs(subset,self.cutoff,limit=min(self.max_images,getattr(state,'_image_limit',self.max_images)))
        elif not 0.<self.cutoff*self.cutoff<float('inf'):
            pairs=((i,j,subset.displacement(i,j),None) for i,j in combinations(range(len(active)),2))
        else:pairs=neighbor_pairs(subset,self.cutoff,self.search)

        def apply(i,j,vector,addition):
            if i!=j:
                for axis,value in enumerate(addition):forces[j][axis]+=value;forces[i][axis]-=value
            if tally is not None:_add_outer(tally,vector,addition)

        for i,j,delta,squared in pairs:
            r=hypot(*delta);p=self._params[labels[i],labels[j],labels[j]];energy,force=self._pair(p,r);energies.append(energy)
            if force:apply(active[i],active[j],tuple(-v for v in delta),tuple(-force*d/r for d in delta))
            for a,b,vector in ((i,j,tuple(-v for v in delta)),(j,i,delta)):
                p=self._params[labels[a],labels[b],labels[b]]
                if self._has_angles and r<p.r0:
                    sites+=1
                    if sites>self.max_sites:raise ValueError('Vashishta neighbor stars exceed max_sites; increase it explicitly')
                    stars[a].append((b,vector,r,p))
        for i,neighbors in enumerate(stars):
            for (j,u,r,pj),(k,v,s,pk) in combinations(neighbors,2):
                p=self._params[labels[i],labels[j],labels[k]]
                if not p.B:continue
                count+=1
                if count>self.max_terms:raise ValueError('Vashishta angular term count exceeds max_terms')
                if not r or not s:raise ValueError('active Vashishta angular sites overlap')
                a=tuple(x/r for x in u);b=tuple(x/s for x in v);cosine=max(-1.,min(1.,fsum(x*y for x,y in zip(a,b))));difference=cosine-p.costheta
                if not difference:continue
                x,y=pj.r0-r,pk.r0-s;screen=-pj.gamma/x-pk.gamma/y;base=log(p.B)+screen
                denom=_log_plus(0.,log(p.C)+2*log(abs(difference)) if p.C else _NEG_INF)
                le=base+2*log(abs(difference))-denom;energies.append(_from_log(1,le))
                angular=_from_log(1 if difference>0 else -1,log(2.)+base+log(abs(difference))-2*denom)
                radial1=_from_log(1,le+log(pj.gamma)-2*log(x)) if pj.gamma else 0.
                radial2=_from_log(1,le+log(pk.gamma)-2*log(y)) if pk.gamma else 0.
                fj=tuple(radial1*aa-angular*(bb-cosine*aa)/r for aa,bb in zip(a,b));fk=tuple(radial2*bb-angular*(aa-cosine*bb)/s for aa,bb in zip(a,b))
                apply(active[i],active[j],u,fj);apply(active[i],active[k],v,fk)
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('Vashishta energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))

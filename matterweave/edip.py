"""Analytic environment-dependent interatomic potentials and image stars."""

from dataclasses import dataclass
from itertools import combinations,product
from math import exp,expm1,fsum,hypot,isfinite,log
from numbers import Integral

from .core import Evaluation
from .covalent import _initialize_mixture,_mixture_records,_Mixture
from .covalent_images import _ActiveSites
from .interactions import _number
from .neighbors import neighbor_pairs,image_pairs,_check_search
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_radial import _signed_plus,_log_plus,_from_log,_log_ratio


_NEG_INF=-float('inf')


def _signed(value):return (1 if value>0 else -1,log(abs(value))) if value else (0,_NEG_INF)


@dataclass(frozen=True)
class _Parameters:
    A: float
    B: float
    a: float
    c: float
    alpha: float
    beta: float
    eta: float
    gamma: float
    lambda_: float
    mu: float
    rho: float
    sigma: float
    Q0: float
    u1: float
    u2: float
    u3: float
    u4: float

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            _number(getattr(self,name),'EDIP '+name,nonnegative=not name.startswith('u'))
            object.__setattr__(self,name,float(getattr(self,name)))
        if self.c>self.a:raise ValueError('EDIP coordination inner cutoff must not exceed its outer cutoff')

    @property
    def cutoff(self):return self.a

    def coordination(self,r):
        if r>=self.a:return 0.,_NEG_INF
        if r<=self.c or not self.alpha:return 1.,_NEG_INF
        span=self.a-self.c;x=(r-self.c)/span;y=(self.a-r)/span;denominator=y*(1+x+x*x)
        value=-self.alpha*x*x*x/denominator
        return exp(value),value+log(3.)+log(self.alpha)+2*log(x)-log(span)-2*log(denominator)

    def tau(self,z):
        first,second=_signed(self.u2),_signed(self.u3);v=_signed(self.u4);base=-self.u4*z
        cross=(first[0]*second[0],first[1]+second[1]+base)
        tail=(-first[0],first[1]+2*base)
        value=_signed_plus(*_signed_plus(*_signed(self.u1),*cross),*tail)
        derivative=_signed_plus(-cross[0]*v[0],cross[1]+v[1],-tail[0]*v[0],tail[1]+v[1]+log(2.))
        return value,derivative


@dataclass(frozen=True)
class EDIP(_Mixture,_VirialPotential):
    """Analytic EDIP/multi with all coordination-dependent force terms.

    Records contain three elements and A,B,a,c,alpha,beta,eta,gamma,
    lambda,mu,rho,sigma,Q0,u1,u2,u3,u4. Directed pair contributions are
    counted once per center, without a half factor. Complete periodic
    neighbor images are intrinsic for cells smaller than the cutoff range.
    """
    records: tuple
    type_elements: tuple = ()
    search: str = 'auto'
    max_images: int = 100000
    max_sites: int = 1000000
    max_terms: int = 10000000

    def __post_init__(self):
        for name in ('max_images','max_sites','max_terms'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,Integral) or value<=0:raise ValueError('EDIP '+name+' must be a positive integer')
            object.__setattr__(self,name,int(value))
        object.__setattr__(self,'type_elements',tuple((t,None if e=='NULL' else e) for t,e in self.type_elements))
        _initialize_mixture(self,'edip',20,lambda key,row:_Parameters(*row[3:]))
        object.__setattr__(self,'type_elements',tuple((int(t),e) for t,e in self.type_elements))
        object.__setattr__(self,'records',tuple(tuple(row[:3])+tuple(map(float,row[3:])) for row in self.records))
        active=set(self._labels.values())-{None}
        for i,j,k in product(active,repeat=3):
            p,q=self._params[i,j,k],self._params[i,k,j]
            if any(getattr(p,name)!=getattr(q,name) for name in ('eta','lambda_','mu','Q0','u1','u2','u3','u4')):
                raise ValueError('EDIP angular coefficients must be symmetric under neighbor exchange')
        _check_search(self.cutoff or 1.,self.search)
        object.__setattr__(self,'_has_energy',any(p.A for key,p in self._params.items() if key[1]==key[2]) or any(p.lambda_ and p.Q0 for p in self._params.values()))

    @classmethod
    def from_file(cls,path,*,type_elements=(),**kwargs):return cls(_mixture_records(path,20),type_elements,**kwargs)

    def coordination(self,state):return self._compute(state,None,describe=True)[1]

    def atomic_energies(self,state):return self._compute(state,None)[2]

    def _evaluate(self,state,tally):return self._compute(state,tally)[0]

    def _compute(self,state,tally,describe=False):
        if any(t not in self._labels for t in state.types):raise ValueError('particle type has no EDIP element mapping')
        active=tuple(i for i,t in enumerate(state.types) if t not in self._excluded_types);forces=[[0.,0.,0.] for _ in state.ids];coordination=[0.]*len(state.ids);atomic=[0.]*len(state.ids)
        if not active or not self.cutoff or (not self._has_energy and not describe):return Evaluation(0.,tuple(map(tuple,forces))),tuple(coordination),tuple(atomic)
        labels=tuple(self._labels[state.types[i]] for i in active);subset=_ActiveSites(state,active);stars=[[] for _ in active];sites=len(active);count=0
        if sites>self.max_sites:raise ValueError('EDIP neighbor stars exceed max_sites')
        unique=state.cell is None or all(not flag or height>2*self.cutoff for flag,height in zip(state.cell.periodic,state.cell.face_heights))
        if not unique or getattr(state,'_sum_periodic_images',False):pairs=image_pairs(subset,self.cutoff,limit=min(self.max_images,getattr(state,'_image_limit',self.max_images)))
        elif not 0.<self.cutoff*self.cutoff<float('inf'):pairs=((i,j,subset.displacement(i,j),None) for i,j in combinations(range(len(active)),2))
        else:pairs=neighbor_pairs(subset,self.cutoff,self.search)
        for i,j,delta,squared in pairs:
            r=hypot(*delta)
            for a,b,vector in ((i,j,tuple(-v for v in delta)),(j,i,delta)):
                p=self._params[labels[a],labels[b],labels[b]]
                if r>=p.a:continue
                sites+=1
                if sites>self.max_sites:raise ValueError('EDIP neighbor stars exceed max_sites; increase it explicitly')
                value,minus_derivative=p.coordination(r);stars[a].append((b,vector,r,p,value,minus_derivative))

        def apply(i,j,vector,addition):
            if i!=j:
                for axis,value in enumerate(addition):forces[j][axis]+=value;forces[i][axis]-=value
            if tally is not None:_add_outer(tally,vector,addition)

        for i,neighbors in enumerate(stars):
            z=fsum(edge[4] for edge in neighbors);coordination[active[i]]=z;energies=[];dz=(0,_NEG_INF)
            for j,vector,r,p,value,minus_derivative in neighbors:
                if not p.A:continue
                if not r and p.B and p.rho:raise ValueError('active EDIP pair cores overlap')
                gap=p.a-r;scale=log(p.A)-p.sigma/gap
                rep=scale+(p.rho*_log_ratio(p.B,r) if p.rho else 0.) if p.B or not p.rho else _NEG_INF
                att=scale-p.beta*z*z;energies.append(_from_log(*_signed_plus(1,rep,-1,att)))
                radial=log(p.sigma)-2*log(gap) if p.sigma else _NEG_INF
                gradient=_log_plus(log(p.rho)-log(r) if p.rho and p.B else _NEG_INF,radial)
                force=_from_log(*_signed_plus(1,rep+gradient,-1,att+radial))
                if force:
                    if not r:raise ValueError('active EDIP radial force is undefined at overlapping sites')
                    apply(active[i],active[j],vector,tuple(force*v/r for v in vector))
                if p.beta and z:dz=_signed_plus(*dz,1,att+log(2.)+log(p.beta)+log(z))
            for left,right in combinations(neighbors,2):
                j,u,r,pj,_,_=left;k,v,s,pk,_,_=right;p=self._params[labels[i],labels[j],labels[k]]
                if not p.lambda_ or not p.Q0:continue
                if not r or not s:raise ValueError('active EDIP angular sites overlap')
                count+=1
                if count>self.max_terms:raise ValueError('EDIP angular term count exceeds max_terms')
                a=tuple(x/r for x in u);b=tuple(x/s for x in v);cosine=max(-1.,min(1.,fsum(x*y for x,y in zip(a,b))));tau,dtau=p.tau(z);delta=_signed_plus(*_signed(cosine),*tau)
                if not delta[0]:continue
                logq=log(p.Q0)-p.mu*z;logy=logq+2*delta[1]
                if logy< -36:y=exp(logy);one=logy
                elif logy<log(50.):y=exp(logy);one=log(-expm1(-y))
                else:y=exp(logy) if logy<709.782712893384 else float('inf');one=0.
                eta=log(p.eta) if p.eta else _NEG_INF;h=_log_plus(one,eta+logy);slope=_log_plus(-y,eta)
                xgap,ygap=pj.a-r,pk.a-s;base=log(p.lambda_)-pj.gamma/xgap-pk.gamma/ygap;le=base+h;energies.append(_from_log(1,le));ldh=base+log(2.)+slope+logq+delta[1]
                angular1=_from_log(delta[0],ldh-log(r));angular2=_from_log(delta[0],ldh-log(s))
                radial1=_from_log(1,le+log(pj.gamma)-2*log(xgap)) if pj.gamma else 0.
                radial2=_from_log(1,le+log(pk.gamma)-2*log(ygap)) if pk.gamma else 0.
                fj=tuple(radial1*aa-angular1*(bb-cosine*aa) for aa,bb in zip(a,b));fk=tuple(radial2*bb-angular2*(aa-cosine*bb) for aa,bb in zip(a,b));apply(active[i],active[j],u,fj);apply(active[i],active[k],v,fk)
                factor=_signed_plus(*dtau,-delta[0] if p.mu else 0,log(p.mu)+delta[1]-log(2.) if p.mu else _NEG_INF)
                dz=_signed_plus(*dz,delta[0]*factor[0],ldh+factor[1])
            for j,vector,r,p,value,minus_derivative in neighbors:
                force=_from_log(dz[0],dz[1]+minus_derivative)
                if force:apply(active[i],active[j],vector,tuple(force*v/r for v in vector))
            atomic[active[i]]=fsum(energies)
        energy=fsum(atomic)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('EDIP energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces))),tuple(coordination),tuple(atomic)

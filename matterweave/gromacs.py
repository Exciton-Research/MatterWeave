"""GROMACS additive force switches for LJ inverse powers and Coulomb charges."""

from dataclasses import dataclass
from math import exp,expm1,fsum,log

from .interactions import _number,_RadialPair
from .special_radial import _signed_plus,_from_log,_log_ratio,_normalize


_NEG_INF=float('-inf')


def _remainder(n,k,v):
    """[(1-v)^(-n)-Taylor_(k-1)]/v^k, without subtracting limits."""
    coefficient=1.
    for j in range(1,k+1):coefficient*=float(n+j-1)/j
    terms=[coefficient];term=coefficient
    for j in range(k+1,100):
        term*=v*(n+j-1)/j;terms.append(term)
        if abs(term)<1e-18*abs(terms[0]):break
    return fsum(terms)


def _power(n,r,inner,cutoff,edge_log,force_shift=False):
    """Log energy/force of a shifted inverse power with outer energy exp(edge_log)."""
    if r>cutoff:return _NEG_INF,_NEG_INF
    h=(cutoff-inner)/cutoff;lr=log(cutoff)
    if r==cutoff:return (_NEG_INF,edge_log-lr+log(n)) if not h and not force_shift else (_NEG_INF,_NEG_INF)
    _number(r,'GROMACS pair distance',positive=True)
    ratio=_log_ratio(cutoff,r);z=n*ratio;zf=(n+1)*ratio
    if not h:
        if force_shift:
            v=(cutoff-r)/cutoff
            if v<=.125:
                return edge_log+2*log(v)+log(_remainder(n,2,v)),edge_log-lr+log(n)+log(v)+log(_remainder(n+1,1,v))
            le=z if z>50 else log(expm1(z)-n*v);lf=zf if zf>50 else log(expm1(zf))
            return edge_log+le,edge_log-lr+log(n)+lf
        le=z if z>50 else log(expm1(z));return edge_log+le,edge_log-lr+log(n)+zf
    if r<=inner:
        le=z if z>50 else log(fsum((expm1(z),-n*h/2,-n*(n+1)*h*h/12)))
        return edge_log+le,edge_log-lr+log(n)+zf
    v=(cutoff-r)/cutoff;t=(r-inner)/(cutoff-inner)
    if v<=.125:
        remaining=(cutoff-r)/(cutoff-inner)
        e=_remainder(n,3,v)+n/(h*h)*((1-remaining/2)+(n+1)*h*(2/3-remaining/4))
        f=n*_remainder(n+1,2,v)+n/(h*h)*((3-2*remaining)+(n+1)*h*(2-remaining))
        return edge_log+3*log(v)+log(e),edge_log-lr+2*log(v)+log(f)
    constant=-n*h/2-n*(n+1)*h*h/12
    shift=n*h*t**3*((3+(n+1)*h)/3-(2+(n+1)*h)*t/4)
    le=z if z>50 else log(fsum((expm1(z),constant,shift)))
    lf=log(n)+zf if zf>50 else log(fsum((n*exp(zf),-n*t*t*((3+(n+1)*h)-(2+(n+1)*h)*t))))
    return edge_log+le,edge_log-lr+lf


@dataclass(frozen=True)
class GromacsLennardJones(_RadialPair):
    """LJ 12-6 plus the source additive cubic/quartic energy correction."""
    epsilon: float = .3
    sigma: float = .9
    inner: float = 1.6
    cutoff: float = 3.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate();_number(self.epsilon,'GROMACS LJ epsilon',nonnegative=True);_number(self.sigma,'GROMACS LJ sigma',nonnegative=True);_number(self.inner,'GROMACS LJ inner cutoff',positive=True)
        if self.epsilon and not self.sigma:raise ValueError('active GROMACS LJ sigma must be positive')
        if self.inner>self.cutoff:raise ValueError('GROMACS LJ inner cutoff must not exceed outer cutoff')
        _normalize(self,('epsilon','sigma','inner','cutoff'))

    def radial(self,r):
        _number(r,'GROMACS LJ distance',nonnegative=True);r=float(r)
        if not self.epsilon:return 0.,0.
        base=log(4.)+log(self.epsilon);ratio=_log_ratio(self.sigma,self.cutoff)
        e12,f12=_power(12,r,self.inner,self.cutoff,base+12*ratio,self.cutoff_mode=='force_shift');e6,f6=_power(6,r,self.inner,self.cutoff,base+6*ratio,self.cutoff_mode=='force_shift')
        energy=_signed_plus(1,e12,-1,e6);force=_signed_plus(1,f12,-1,f6)
        return _from_log(*energy),_from_log(*force)

    @classmethod
    def mixture(cls,coefficients,*,inner=1.6,cutoff=3.,mixing='geometric',cutoff_mode='none',search='auto',special_bonds=None):
        from .core import particle_type
        from .gaussian_pairs import _mixed_height
        from .potentials import _mix_distance
        from .radial_mixture import RadialMixture
        if mixing not in ('geometric','arithmetic','sixthpower'):raise ValueError('GROMACS LJ mixing must be geometric, arithmetic or sixthpower')
        params={}
        for row in coefficients:
            if len(row) not in (4,6):raise ValueError('GROMACS LJ coefficients require two types, epsilon, sigma and optional inner/outer cutoffs')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in params:raise ValueError('duplicate GROMACS LJ type pair')
            params[key]=cls(*row[2:4],*(row[4:] if len(row)==6 else (inner,cutoff)),cutoff_mode=cutoff_mode)
        types=sorted({i for key in params for i in key})
        if not types or any((i,i) not in params for i in types):raise ValueError('GROMACS LJ mixing requires like coefficients for every type')
        for i in types:
            for j in types:
                if i>=j or (i,j) in params:continue
                a,b=params[i,i],params[j,j]
                params[i,j]=cls(_mixed_height(a.epsilon,b.epsilon,a.sigma,b.sigma,mixing),_mix_distance(a.sigma,b.sigma,mixing),_mix_distance(a.inner,b.inner,mixing),_mix_distance(a.cutoff,b.cutoff,mixing),cutoff_mode)
        return RadialMixture(tuple((*key,p) for key,p in sorted(params.items())),search=search,special_bonds=special_bonds)


@dataclass(frozen=True)
class GromacsCoulomb(_RadialPair):
    """Point charges with a GROMACS additive force switch; not a long-range solver."""
    inner: float = 1.2
    cutoff: float = 3.4
    dielectric: float = 1.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    uses_charges = True
    coulomb_weights = True
    variable_inputs = True

    def __post_init__(self):
        self._validate();_number(self.inner,'GROMACS Coulomb inner cutoff',nonnegative=True);_number(self.dielectric,'GROMACS Coulomb dielectric',positive=True)
        if self.inner>self.cutoff:raise ValueError('GROMACS Coulomb inner cutoff must not exceed outer cutoff')
        _normalize(self,('inner','cutoff','dielectric'))

    def _kernel(self,r,charge_log=0.,sign=1):
        _number(r,'GROMACS Coulomb distance',nonnegative=True);r=float(r)
        if not sign:return 0.,0.
        energy,force=_power(1,r,self.inner,self.cutoff,charge_log-log(self.dielectric)-log(self.cutoff),self.cutoff_mode=='force_shift')
        return _from_log(sign,energy),_from_log(sign,force)

    def radial(self,r):return self._kernel(r)

    def _particle_radial(self,state,i,j,r):
        a,b=state.charges[i],state.charges[j]
        if not a or not b:return 0.,0.
        return self._kernel(r,log(abs(a))+log(abs(b)),1 if (a>0)==(b>0) else -1)

    def _particle_cutoff(self,state,i,j):return self._particle_radial(state,i,j,self.cutoff)

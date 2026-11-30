"""Born/Gaussian and Pedone wells, Uhlenbeck-Ford fluids and harmonic repulsion."""

from dataclasses import dataclass
from math import exp,expm1,isfinite,log,log1p

from .interactions import _number,_RadialPair
from .special_radial import _from_log,_signed_plus,_log_abs_expm1,_normalize


def _term(coefficient,exponent=0.):
    return (1 if coefficient>0 else -1,log(abs(coefficient))+exponent) if coefficient else (0,float('-inf'))


def _sum(terms):
    sign,value=0,float('-inf')
    for s,v in terms:sign,value=_signed_plus(sign,value,s,v)
    return _from_log(sign,value)


def _settings(p,names,positive=(),nonnegative=()):
    p._validate()
    for name in names:_number(getattr(p,name),type(p).__name__+' '+name,positive=name in positive,nonnegative=name in nonnegative)
    _normalize(p,(*names,'cutoff'))


@dataclass(frozen=True)
class BornGaussian(_RadialPair):
    """amplitude*exp(-alpha*r)-attraction*exp(-beta*(r-center)^2)."""
    amplitude: float = 1.
    alpha: float = 2.
    attraction: float = .3
    beta: float = 3.
    center: float = 1.2
    cutoff: float = 3.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):_settings(self,('amplitude','alpha','attraction','beta','center'),nonnegative=('alpha','beta'))

    def radial(self,r):
        _number(r,'Born/Gaussian distance',nonnegative=True);r=float(r);d=r-self.center
        a=_term(self.amplitude,-self.alpha*r) if self.amplitude else _term(0.)
        b=_term(-self.attraction,-self.beta*d*d) if self.attraction and self.beta else _term(-self.attraction)
        fa=(a[0],a[1]+log(self.alpha)) if self.alpha and a[0] else _term(0.)
        fb=(b[0]*(1 if d>0 else -1),b[1]+log(2.)+log(self.beta)+log(abs(d))) if self.beta and d and b[0] and isfinite(d) else _term(0.)
        return _sum((a,b)),_sum((fa,fb))


@dataclass(frozen=True)
class Pedone(_RadialPair):
    """Non-Coulomb Morse well plus repulsion/r^12 of the PMMCS model."""
    depth: float = .2
    alpha: float = 2.
    length: float = 1.1
    repulsion: float = .01
    cutoff: float = 3.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):_settings(self,('depth','alpha','length','repulsion'),nonnegative=('depth','alpha','repulsion'))

    def radial(self,r):
        _number(r,'Pedone distance',nonnegative=True);r=float(r)
        if self.repulsion and not r:raise ValueError('Pedone inverse-power cores overlap')
        energy=[];force=[]
        if self.depth:
            x=-self.alpha*(r-self.length) if self.alpha else 0.;base=log(self.depth)+x
            # exp(x)-2 for energy and exp(x)-1 for force; preserve the
            # stationary well force without subtracting two rounded powers.
            se,le=_log_abs_expm1(x-log(2.));energy.append((se,base+log(2.)+le))
            if self.alpha:
                sf,lf=_log_abs_expm1(x);force.append((sf,base+log(2.)+log(self.alpha)+lf))
        if self.repulsion:
            inverse=log(self.repulsion)-12*log(r);energy.append((1,inverse));force.append((1,inverse+log(12.)-log(r)))
        return _sum(energy),_sum(force)


@dataclass(frozen=True)
class UhlenbeckFord(_RadialPair):
    """-epsilon*log(1-exp(-(r/sigma)^2)), with stable core and far tails."""
    epsilon: float = 1.
    sigma: float = 1.
    cutoff: float = 3.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):_settings(self,('epsilon','sigma'),positive=('sigma',),nonnegative=('epsilon',))

    def radial(self,r):
        if not self.epsilon:return 0.,0.
        _number(r,'Uhlenbeck-Ford distance',positive=True);r=float(r);lr=log(r);le=log(self.epsilon);scaled=r/self.sigma;x=scaled*scaled
        if not isfinite(x):return 0.,0.
        lx=2*(lr-log(self.sigma))
        if x<.5:
            # Preserve log(x) when the squared distance is subnormal or
            # rounds to zero; its relative rounding is then much larger
            # than the analytic core remainder.
            if x<1e-16:ld=lx-.5*x;ratio=-.5*x
            else:
                denominator=-expm1(-x);ld=log(denominator);ratio=log(x/denominator)-x
            value=-ld
            return _from_log(1,le+log(value)),_from_log(1,log(2.)+le-lr+ratio)
        lx=log(x);tail=exp(-x);ld=log1p(-tail)
        energy=le+log(-ld) if x<36 else le-x
        force=log(2.)+le+lx-lr-x-ld
        return _from_log(1,energy),_from_log(1,force)

    @classmethod
    def mixture(cls,coefficients,*,mixing='geometric',cutoff=3.,cutoff_mode='none',search='auto',special_bonds=None):
        return _mixture(cls,coefficients,mixing,cutoff,cutoff_mode,search,special_bonds)


@dataclass(frozen=True)
class HarmonicRepulsion(_RadialPair):
    """stiffness*(cutoff-r)^2 inside cutoff, with the half absorbed in stiffness."""
    stiffness: float = .2
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):_settings(self,('stiffness',),nonnegative=('stiffness',))

    def radial(self,r):
        _number(r,'harmonic repulsion distance',nonnegative=True);r=float(r)
        if not self.stiffness or r>=self.cutoff:return 0.,0.
        gap=self.cutoff-r;value=log(self.stiffness)+log(gap)
        return _from_log(1,value+log(gap)),_from_log(1,log(2.)+value)

    @classmethod
    def mixture(cls,coefficients,*,mixing='geometric',cutoff=2.5,cutoff_mode='none',search='auto',special_bonds=None):
        return _mixture(cls,coefficients,mixing,cutoff,cutoff_mode,search,special_bonds)


def _mixture(cls,coefficients,mixing,cutoff,cutoff_mode,search,special):
    from .core import particle_type
    from .gaussian_pairs import _mixed_height
    from .potentials import _mix_distance
    from .radial_mixture import RadialMixture
    if mixing not in ('geometric','arithmetic','sixthpower'):raise ValueError('fluid mixing must be geometric, arithmetic or sixthpower')
    params={};fluid=cls is UhlenbeckFord
    for row in coefficients:
        if len(row) not in ((4,5) if fluid else (4,)):raise ValueError('invalid fluid mixture coefficient count')
        a,b=sorted(map(particle_type,row[:2]));key=(a,b)
        if key in params:raise ValueError('duplicate fluid mixture type pair')
        params[key]=(cls(*row[2:4],cutoff=row[4] if len(row)==5 else cutoff,cutoff_mode=cutoff_mode) if fluid
            else cls(*row[2:4],cutoff_mode=cutoff_mode))
    types=sorted({i for key in params for i in key})
    if not types or any((i,i) not in params for i in types):raise ValueError('fluid mixing requires like coefficients for every type')
    for i in types:
        for j in types:
            if i>=j or (i,j) in params:continue
            a,b=params[i,i],params[j,j];wa,wb=(a.sigma,b.sigma) if fluid else (a.cutoff,b.cutoff)
            strength=_mixed_height(a.epsilon if fluid else a.stiffness,b.epsilon if fluid else b.stiffness,wa,wb,mixing)
            radius=_mix_distance(a.cutoff,b.cutoff,mixing)
            params[i,j]=(cls(strength,_mix_distance(wa,wb,mixing),radius,cutoff_mode) if fluid else cls(strength,radius,cutoff_mode))
    return RadialMixture(tuple((*key,p) for key,p in sorted(params.items())),search=search,special_bonds=special)

"""Beck cores, variable-exponent Pirani wells and Wang-Frenkel finite wells."""

from dataclasses import dataclass
from math import exp,expm1,fsum,hypot,isfinite,log,log1p
from numbers import Integral

from .interactions import _number,_RadialPair


_NEGATIVE_INFINITY=float('-inf')


def _log_plus(a,b):
    if a==_NEGATIVE_INFINITY:return b
    if b==_NEGATIVE_INFINITY:return a
    high,low=max(a,b),min(a,b)
    return high+log1p(exp(low-high))


def _signed_plus(first,a,second,b):
    if not first or a==_NEGATIVE_INFINITY:return second,b
    if not second or b==_NEGATIVE_INFINITY:return first,a
    if not isfinite(a) or not isfinite(b):raise ValueError('radial energy or force exceeds the finite range')
    if first==second:return first,_log_plus(a,b)
    if a==b:return 0,_NEGATIVE_INFINITY
    if b>a:first,a,b=second,b,a
    return first,a+log(-expm1(b-a))


def _from_log(sign,value):
    if not sign or value==_NEGATIVE_INFINITY:return 0.
    try:result=sign*exp(value)
    except OverflowError as exc:raise ValueError('radial energy or force exceeds the finite range') from exc
    if not isfinite(result):raise ValueError('radial energy or force exceeds the finite range')
    return result


def _log_ratio(first,second):
    difference=first-second
    return log1p(difference/second) if abs(difference)<.5*second else log(first)-log(second)


def _log_abs_expm1(x):
    if not x:return 0,_NEGATIVE_INFINITY
    return (1,x+log1p(-exp(-x))) if x>50 else (1 if x>0 else -1,log(abs(expm1(x))))


def _normalize(p,names):
    for name in names:object.__setattr__(p,name,float(getattr(p,name)))


@dataclass(frozen=True)
class Beck(_RadialPair):
    """A*exp(-alpha*r-beta*r^6)-B/(r^2+a^2)^3*(1+(2.709+3*a^2)/(r^2+a^2))."""
    amplitude: float = 399.671876712
    dispersion: float = .0000867636112694
    core: float = .675
    alpha: float = 4.39
    beta: float = .0003746
    cutoff: float = 8.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate()
        for name in ('amplitude','dispersion','core'):_number(getattr(self,name),'Beck '+name)
        for name in ('alpha','beta'):_number(getattr(self,name),'Beck '+name,nonnegative=True)
        _normalize(self,('amplitude','dispersion','core','alpha','beta','cutoff'))

    def radial(self,r):
        _number(r,'Beck distance',nonnegative=True);r=float(r);lr=log(r) if r else _NEGATIVE_INFINITY
        se=sf=sa=0;le=lf=la=lfa=_NEGATIVE_INFINITY
        if self.amplitude:
            sixth=log(self.beta)+6*lr if self.beta and r else _NEGATIVE_INFINITY
            if sixth<=log(1e4):
                attenuation=self.alpha*r+(exp(sixth) if sixth!=_NEGATIVE_INFINITY else 0.)
                se=sf=1 if self.amplitude>0 else -1;le=log(abs(self.amplitude))-attenuation
                derivative=_log_plus(log(self.alpha) if self.alpha else _NEGATIVE_INFINITY,
                    log(6.)+log(self.beta)+5*lr if self.beta and r else _NEGATIVE_INFINITY)
                lf=le+derivative
        if self.dispersion:
            radius=hypot(r,self.core)
            if not radius:raise ValueError('active Beck inverse-power centers overlap')
            h=log(radius);correction=_log_plus(log(2.709)-2*h,log(3.)+2*(log(abs(self.core))-h) if self.core else _NEGATIVE_INFINITY)
            sa=1 if self.dispersion>0 else -1
            la=log(abs(self.dispersion))-6*h+_log_plus(0.,correction)
            if r:lfa=log(abs(self.dispersion))+lr-8*h+_log_plus(log(6.),log(8.)+correction)
        energy=_from_log(*_signed_plus(se,le,-sa,la));force=_from_log(*_signed_plus(sf,lf,-sa,lfa))
        return energy,force


@dataclass(frozen=True)
class Pirani(_RadialPair):
    """Improved LJ with n(r)=alpha*(r/length)^2+beta and attractive gamma."""
    alpha: float = 4.
    beta: float = 8.
    gamma: float = 6.
    length: float = 1.
    epsilon: float = 1.
    cutoff: float = 3.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate();_number(self.alpha,'Pirani alpha',nonnegative=True);_number(self.epsilon,'Pirani well depth',nonnegative=True)
        for name in ('beta','gamma','length'):_number(getattr(self,name),'Pirani '+name,positive=True)
        _normalize(self,('alpha','beta','gamma','length','epsilon','cutoff'))

    def radial(self,r):
        if not self.epsilon:return 0.,0.
        _number(r,'Pirani distance',positive=True);r=float(r)
        if r==self.length:return -self.epsilon,0.
        length=_log_ratio(r,self.length);lt=log(self.alpha)+2*length if self.alpha else _NEGATIVE_INFINITY
        t=exp(lt) if lt<709.782712893384 else float('inf');n=self.beta+t;ln=_log_plus(log(self.beta),lt)
        if not isfinite(n):
            if length<0:raise ValueError('Pirani repulsion exceeds the finite range')
            scale=log(self.epsilon)-self.gamma*length
            return -_from_log(1,scale),-_from_log(1,scale+log(self.gamma)-log(r))
        difference=n-self.gamma;z=-difference*length;logeps=log(self.epsilon);base=logeps-self.gamma*length
        if abs(z)<.5:
            terms=[1.];derivatives=[.5];term=1.
            for k in range(1,35):
                term*=z/(k+1);terms.append(term)
                if k>=2:derivatives.append(k*term/z if z else 0.)
            relative=fsum(terms);slope=fsum(derivatives)
            # The k=1 derivative is .5; higher terms are accumulated above.
            if z:ratio=slope/relative
            else:ratio=.5
            scale=base+log(relative)
            e_sign,e_log=_signed_plus(-1,base,-1 if length>0 else 1,scale+log(self.gamma)+log(abs(length)))
        else:
            logz=log(abs(difference))+log(abs(length))
            if z>0:
                tail=exp(-z);scale=logeps-n*length+log1p(-tail)-logz;ratio=1/(1-tail)-1/z
            else:
                tail=exp(z);scale=base+log1p(-tail)-logz;ratio=-tail/(1-tail)-1/z
            sign=1 if difference>0 else -1
            e_sign,e_log=_signed_plus(sign,logeps+log(self.gamma)-log(abs(difference))-n*length,
                -sign,logeps+ln-log(abs(difference))-self.gamma*length)
        factor=1+2*length*ratio
        bsign,blog=_signed_plus(1,log(self.beta),1 if factor>0 else -1 if factor<0 else 0,
            lt+log(abs(factor)) if factor else _NEGATIVE_INFINITY)
        fsign=-bsign if length>0 else bsign
        return _from_log(e_sign,e_log),_from_log(fsign,scale+log(self.gamma)+log(abs(length))-log(r)+blog)


@dataclass(frozen=True)
class WangFrenkel(_RadialPair):
    """Finite well epsilon*A*((sigma/r)^(2mu)-1)*((cutoff/r)^(2mu)-1)^(2nu)."""
    epsilon: float = 1.
    sigma: float = 1.
    nu: int = 1
    mu: int = 1
    cutoff: float = 2.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate();_number(self.epsilon,'Wang-Frenkel well depth',nonnegative=True);_number(self.sigma,'Wang-Frenkel sigma',positive=True)
        for name in ('nu','mu'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,Integral) or not 0<value<=2147483647:raise ValueError('Wang-Frenkel exponents must be positive 32-bit integers')
            object.__setattr__(self,name,int(value))
        _normalize(self,('epsilon','sigma','cutoff'))
        if self.cutoff<=self.sigma:raise ValueError('Wang-Frenkel cutoff must exceed sigma')
        q=2*self.mu*_log_ratio(self.cutoff,self.sigma);d=-expm1(-q);minimum=log1p(-d/(1+2*self.nu))
        object.__setattr__(self,'_log_q',q);object.__setattr__(self,'_d',d);object.__setattr__(self,'_minimum_power',minimum)

    @property
    def minimum(self):return self.sigma*exp(-self._minimum_power/(2*self.mu))

    def radial(self,r):
        if not self.epsilon or r>=self.cutoff:return 0.,0.
        _number(r,'Wang-Frenkel distance',positive=True);r=float(r)
        p=2*self.mu;a=p*_log_ratio(self.sigma,r);b=p*_log_ratio(self.cutoff,r);c=-expm1(-b)
        difference=(exp(-b)*expm1(a)/self._d) if a<0 else (-exp(-self._log_q)*expm1(-a)/self._d)
        change=log1p(difference) if abs(difference)<.5 else log(c)-log(self._d)
        ratio=a+log1p(1/(2*self.nu))+change
        log_minimum=log(self._d)-log1p(2*self.nu);common=log(self.epsilon)+2*self.nu*ratio-log_minimum
        sign,value=_log_abs_expm1(a);energy=_from_log(sign,common+value)
        sign,value=_log_abs_expm1(a-self._minimum_power)
        force=_from_log(sign,common+log(p)-log(r)-log(c)+log(2*self.nu)+log1p(exp(-self._log_q)/(2*self.nu))+value)
        return energy,force

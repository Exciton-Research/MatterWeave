"""Linear and nonlinear elastic-plastic-adhesive sphere contact memory."""

from dataclasses import dataclass,field
from math import isfinite,sqrt

from .granular_sds import GranularSDS,GranularSDSPlane
from .interactions import _number


def _branch(overlap,maximum,k1,k2,reference,kc,m,n,cohesion):
    loading=k1*overlap**m
    unloading=k2*(overlap**m-reference)
    adhesion=kc*overlap**n
    if unloading>=loading:
        elastic,extra=loading,0.
    elif unloading>-adhesion:
        elastic,extra=unloading,0.
    else:
        elastic,extra=-adhesion,adhesion
    # Integrate the frozen-memory force continuously from zero overlap.
    # The adhesive/unloading intersection is unique for m,n>=1.
    if not reference:edge=0.
    elif m==n:edge=(k2*reference/(k2+kc))**(1/m)
    else:
        lo,hi=0.,maximum
        for _ in range(64):
            mid=.5*(lo+hi)
            if mid==lo or mid==hi:break
            if k2*mid**m+kc*mid**n<k2*reference:lo=mid
            else:hi=mid
        edge=.5*(lo+hi)
    start=min(overlap,edge)
    energy=-kc*start**(n+1)/(n+1)-cohesion*overlap
    if overlap>edge:
        stop=min(overlap,maximum)
        energy+=k2*((stop**(m+1)-edge**(m+1))/(m+1)-reference*(stop-edge))
        if overlap>maximum:energy+=k1*(overlap**(m+1)-maximum**(m+1))/(m+1)
    return elastic-cohesion,abs(elastic+extra),energy


class _PlasticMemory:
    contact_history_size=8

    def __post_init__(self):
        _number(self.cohesion_force,'plastic cohesive force',nonnegative=True)
        _number(self.adhesive_stiffness,'plastic adhesive stiffness',nonnegative=True)
        if self.limit_damping or self.damping in ('tsuji','coeff_restitution'):
            raise ValueError('plastic contacts require damping without a limit or restitution fit')
        super().__post_init__()

    def _normal_contact(self,overlap,reff,meff,normal_speed,memory,dt):
        if len(memory)!=1 or memory[0]<0:
            raise ValueError('plastic contacts require their nonnegative maximum-overlap memory')
        maximum=max(memory[0],overlap)
        a,k1,k2,reference,kc,m,n=self._plastic_parameters(overlap,maximum,reff)
        force,critical,energy=_branch(overlap,maximum,k1,k2,reference,kc,m,n,self.cohesion_force)
        prefactor=self._damping_prefactor(a,meff)
        return (a,force-prefactor*normal_speed,energy,critical,prefactor),(maximum if dt else memory[0],)


class _LinearPlastic(_PlasticMemory):
    def __post_init__(self):
        super().__post_init__()
        _number(self.unloading_stiffness,'maximum unloading stiffness',positive=True)
        _number(self.plastic_range,'plastic overlap range',nonnegative=True)
        if self.unloading_stiffness<self.normal_stiffness:
            raise ValueError('plastic unloading stiffness must not be below loading stiffness')

    def _plastic_parameters(self,overlap,maximum,reff):
        k1,upper=self.normal_stiffness,self.unloading_stiffness
        if upper==k1:k2=k1
        elif not self.plastic_range:k2=upper
        else:
            # Factorized ratio avoids a division by upper-k1 at the elastic limit.
            ratio=(maximum/(2*reff))*((upper-k1)/upper)/self.plastic_range
            k2=k1+(upper-k1)*min(1.,ratio)
        reference=(1-k1/k2)*maximum
        return sqrt(overlap*reff),k1,k2,reference,self.adhesive_stiffness,1.,1.


@dataclass(frozen=True)
class LinearPlasticContact(_LinearPlastic,GranularSDS):
    """Linear loading, maximum-dependent unloading and adhesive contact."""
    method: str = field(default='hooke',init=False)
    unloading_stiffness: float = 5e4
    adhesive_stiffness: float = 200.
    plastic_range: float = .5
    cohesion_force: float = 0.


@dataclass(frozen=True)
class LinearPlasticPlane(_LinearPlastic,GranularSDSPlane):
    """Fixed-plane linear elastic-plastic-adhesive contact."""
    method: str = field(default='hooke',init=False)
    unloading_stiffness: float = 5e4
    adhesive_stiffness: float = 200.
    plastic_range: float = .5
    cohesion_force: float = 0.


class _NonlinearPlastic(_PlasticMemory):
    def __post_init__(self):
        _number(self.young_modulus,'plastic Young modulus',positive=True)
        _number(self.poisson_ratio,'plastic Poisson ratio')
        _number(self.plastic_fraction,'plastic fraction',nonnegative=True)
        if not -1<self.poisson_ratio<.5 or self.plastic_fraction>=1:
            raise ValueError('plastic material requires -1<Poisson ratio<0.5 and 0<=plastic fraction<1')
        for name in ('loading_exponent','adhesive_exponent'):
            _number(getattr(self,name),'plastic '+name)
            if getattr(self,name)<1:raise ValueError('plastic force exponents must be at least one')
        E,nu=self.young_modulus,self.poisson_ratio
        stiffness=(4./3)*(E/(2*(1-nu*nu)))
        if not isfinite(stiffness) or not stiffness>0:
            raise ValueError('plastic material stiffness exceeds the finite range')
        object.__setattr__(self,'normal_stiffness',stiffness)
        if self.tangential_stiffness is None:
            object.__setattr__(self,'tangential_stiffness',8*E/(4*(2-nu)*(1+nu)))
        super().__post_init__()

    def _plastic_parameters(self,overlap,maximum,reff):
        m,n=self.loading_exponent,self.adhesive_exponent
        fraction=self.plastic_fraction
        k1=self.normal_stiffness*reff**(2-m)
        k2=k1/(1-fraction)
        reference=fraction*maximum**m
        # The current source implementation includes 2 in this contact radius.
        a=sqrt(2*fraction**(1/m)*maximum*reff)
        return a,k1,k2,reference,self.adhesive_stiffness*reff**(2-n),m,n


@dataclass(frozen=True)
class NonlinearPlasticContact(_NonlinearPlastic,GranularSDS):
    """Power-law elastic-plastic-adhesive contact with material stiffness."""
    normal_stiffness: float = field(default=0.,init=False)
    method: str = field(default='hertz',init=False)
    tangential: str = 'mindlin'
    young_modulus: float = 1e4
    poisson_ratio: float = .3
    plastic_fraction: float = .5
    cohesion_force: float = 0.
    adhesive_stiffness: float = 1000.
    loading_exponent: float = 1.5
    adhesive_exponent: float = 1.


@dataclass(frozen=True)
class NonlinearPlasticPlane(_NonlinearPlastic,GranularSDSPlane):
    """Fixed-plane nonlinear elastic-plastic-adhesive contact."""
    normal_stiffness: float = field(default=0.,init=False)
    method: str = field(default='hertz',init=False)
    tangential: str = 'mindlin'
    young_modulus: float = 1e4
    poisson_ratio: float = .3
    plastic_fraction: float = .5
    cohesion_force: float = 0.
    adhesive_stiffness: float = 1000.
    loading_exponent: float = 1.5
    adhesive_exponent: float = 1.

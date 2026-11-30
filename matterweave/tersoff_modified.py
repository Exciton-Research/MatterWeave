"""Modified Tersoff cutoff, angular response and independent bond exponents."""

from dataclasses import dataclass
from math import cos,exp,log,log1p,pi,sin

from .covalent import Tersoff,_Mixture,_initialize_mixture,_mixture_records,_record
from .interactions import _number
from .potentials import _VirialPotential


@dataclass(frozen=True)
class TersoffModified(_VirialPotential):
    """MOD/MOD-C bond order with explicit analytic energy derivatives."""

    m: int = 1
    lambda3: float = 2.3890327
    h: float = -.365
    eta: float = 1.
    beta: float = 1.
    lambda2: float = 1.345797
    B: float = 121.00047
    R: float = 3.
    D: float = .3
    lambda1: float = 3.2300135
    A: float = 3281.5905
    n: float = .93810551
    c1: float = .20173476
    c2: float = 730418.72
    c3: float = 1000000.
    c4: float = 1.
    c5: float = 26.
    c0: float = 0.

    def __post_init__(self):
        if type(self.m) is not int or self.m not in (1,3):
            raise ValueError('modified Tersoff m must be 1 or 3')
        for name in ('eta','n','R','D','c3'):
            _number(getattr(self,name),name,positive=True)
        for name in ('beta','lambda1','lambda2','A','B','c1','c2','c4','c5'):
            _number(getattr(self,name),name,nonnegative=True)
        for name in ('h','lambda3','c0'):
            _number(getattr(self,name),name)
        if self.D > self.R:
            raise ValueError('modified Tersoff D must not exceed R')

    @property
    def cutoff(self):
        return self.R+self.D

    @classmethod
    def from_file(cls,path,*,element,constant_term=False):
        if type(constant_term) is not bool:
            raise ValueError('constant_term must be true or false')
        values = _record(path,element,21 if constant_term else 20)
        if values[0] not in (1.,3.):
            raise ValueError('modified Tersoff m must be 1 or 3')
        return cls(int(values[0]),*values[1:])

    def _parameters(self,i,j,k):
        return self

    def _cut(self,r):
        if r <= self.R-self.D:
            return 1.,0.
        if r >= self.cutoff:
            return 0.,0.
        x = pi*(r-self.R)/(2*self.D)
        return .5-9/16*sin(x)-1/16*sin(3*x),-3*pi/(32*self.D)*(3*cos(x)+cos(3*x))

    def _angular(self,cosine):
        delta = self.h-cosine
        q = delta*delta
        denominator = self.c3+q
        gaussian = exp(-self.c5*q)
        angular = self.c1+self.c2*q/denominator*(1+self.c4*gaussian)
        derivative = -2*delta*self.c2*(self.c3/denominator**2*(1+self.c4*gaussian)
                                      -q/denominator*self.c4*self.c5*gaussian)
        return angular,derivative

    def _bond(self,zeta):
        if zeta <= 0 or self.beta == 0:
            return 1.,0.
        x = self.eta*(log(self.beta)+log(zeta))
        softplus = x+log1p(exp(-x)) if x > 0 else log1p(exp(x))
        bond = exp(-softplus/(2*self.n))
        fraction = 1/(1+exp(-x)) if x >= 0 else exp(x)/(1+exp(x))
        return bond,-.5*self.eta/self.n*bond*fraction/zeta

    def _radial_terms(self,r,fc,dfc):
        repulsion = self.A*exp(-self.lambda1*r)
        attraction = -self.B*exp(-self.lambda2*r)
        return (fc*(repulsion+self.c0),fc*attraction,
                dfc*(repulsion+self.c0)-fc*self.lambda1*repulsion,
                (dfc-fc*self.lambda2)*attraction)

    _evaluate = Tersoff._evaluate


@dataclass(frozen=True)
class TersoffModifiedMixture(_Mixture,_VirialPotential):
    """Explicit ordered MOD triplets; optional final c0 is canonicalized."""

    records: tuple
    type_elements: tuple = ()

    def __post_init__(self):
        records = tuple(tuple(row)+(0.,) if len(row) == 20 else tuple(row) for row in self.records)
        object.__setattr__(self,'records',records)

        def parameters(key,row):
            values = list(row[3:])
            if values[0] not in (1.,3.):
                raise ValueError('modified Tersoff m must be 1 or 3')
            if key[1] != key[2]:
                # These bond-order pair exponents are unused by an angular row.
                values[3],values[11] = 1.,1.
            return TersoffModified(int(values[0]),*values[1:])

        _initialize_mixture(self,'modified',21,parameters)

    @classmethod
    def from_file(cls,path,*,type_elements=(),constant_term=False):
        if type(constant_term) is not bool:
            raise ValueError('constant_term must be true or false')
        return cls(_mixture_records(path,21 if constant_term else 20),type_elements)

    _evaluate = Tersoff._evaluate

"""SU(2) matrix layers and stable Clebsch-Gordan bispectrum contractions."""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import factorial,fsum,sqrt

from .differentiation import Scalar,compose,value


def _add(a,b):return a[0]+b[0],a[1]+b[1]
def _mul(a,b):return a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]
def _scale(a,c):return a[0]*c,a[1]*c
def _conjugate(a):return a[0],-a[1]


def matrix_layers(a,b,twojmax):
    """Doubled-j unitary representations, flattened ma fastest within mb."""
    layers=[((1.,0.),)];ca,cb=_conjugate(a),_conjugate(b)
    for j in range(1,twojmax+1):
        dim=j+1;layer=[(0.,0.)]*(dim*dim);previous=layers[-1]
        for mb in range(j//2+1):
            for ma in range(j):
                old=previous[mb*j+ma];index=mb*dim+ma
                layer[index]=_add(layer[index],_scale(_mul(ca,old),sqrt((j-ma)/(j-mb))))
                layer[index+1]=_scale(_mul(cb,old),-sqrt((ma+1)/(j-mb)))
        for mb in range(j//2+1):
            for ma in range(dim):layer[(j-mb)*dim+j-ma]=_scale(_conjugate(layer[mb*dim+ma]),-1. if (ma-mb)%2 else 1.)
        layers.append(tuple(layer))
    return tuple(layers)


@lru_cache(maxsize=8192)
def clebsch(j1,j2,j,ma1,ma2):
    """Source phase convention; all angular momenta are doubled integers."""
    aa=2*ma1-j1;bb=2*ma2-j2;twom=aa+bb+j
    if twom%2:return 0.
    m=twom//2
    if not 0<=m<=j or (j1+j2-j)%2 or not abs(j1-j2)<=j<=j1+j2:return 0.
    x=(j1+j2-j)//2;y=(j1-j2+j)//2;z=(-j1+j2+j)//2
    first=(j-j2+aa)//2;second=(j-j1-bb)//2;upper=min(x,(j1-aa)//2,(j2+bb)//2);total=Fraction(0)
    for k in range(max(0,-first,-second),upper+1):
        denominator=factorial(k)*factorial(x-k)*factorial((j1-aa)//2-k)*factorial((j2+bb)//2-k)*factorial(first+k)*factorial(second+k)
        total+=Fraction(-1 if k%2 else 1,denominator)
    if not total:return 0.
    square=Fraction(factorial(x)*factorial(y)*factorial(z),factorial((j1+j2+j)//2+1))*total*total*(j+1)
    for argument in (ma1,j1-ma1,ma2,j2-ma2,m,j-m):square*=factorial(argument)
    return (-1. if total<0 else 1.)*sqrt(float(square))


def indices(twojmax):
    return tuple((j1,j2,j) for j1 in range(twojmax+1) for j2 in range(j1+1) for j in range(j1-j2,min(twojmax,j1+j2)+1,2) if j>=j1)


@lru_cache(maxsize=256)
def contraction_terms(j1,j2,j):
    couplings=[]
    for ma1,ma2 in product(range(j1+1),range(j2+1)):
        coefficient=clebsch(j1,j2,j,ma1,ma2)
        if coefficient:couplings.append((ma1,ma2,(2*ma1-j1+2*ma2-j2+j)//2,coefficient))
    return tuple((mb1*(j1+1)+ma1,mb2*(j2+1)+ma2,mb*(j+1)+ma,ca*cb)
        for ma1,ma2,ma,ca in couplings for mb1,mb2,mb,cb in couplings)


def contract(first,second,third,j1,j2,j,self_channels=(True,True,True),subtract_self=True,normalize=False):
    """Contract neighbor-only fields, with an exact isolated-site baseline.

    A telescoping product computes (S+V)^3-S^3 without subtracting complete
    nearly equal bispectra. Scalar inputs retain the full analytic chain
    rule through a single contraction node with accumulated local partials.
    """
    values=[];arguments={};partials={}
    def add(argument,derivative):
        if isinstance(argument,Scalar) and derivative:
            key=id(argument);arguments[key]=argument;partials.setdefault(key,[]).append(derivative)
    for ia,ib,ic,coefficient in contraction_terms(j1,j2,j):
        va=complex(*(value(x) for x in first[ia]));vb=complex(*(value(x) for x in second[ib]));vc=complex(*(value(x) for x in third[ic]));sa=float(self_channels[0] and ia//(j1+1)==ia%(j1+1));sb=float(self_channels[1] and ib//(j2+1)==ib%(j2+1));sc=float(self_channels[2] and ic//(j+1)==ic%(j+1));a=complex(fsum((sa,va.real)),va.imag);b=complex(fsum((sb,vb.real)),vb.imag);c=complex(fsum((sc,vc.real)),vc.imag)
        values.extend((coefficient*(va*b*c.conjugate()).real,coefficient*sa*(vb*c.conjugate()).real,coefficient*sa*sb*vc.real))
        ar,ai=a.real,a.imag;br,bi=b.real,b.imag;cr,ci=c.real,c.imag
        for argument,derivative in zip((*first[ia],*second[ib],*third[ic]),(br*cr+bi*ci,-bi*cr+br*ci,ar*cr+ai*ci,-ai*cr+ar*ci,ar*br-ai*bi,ar*bi+ai*br)):
            add(argument,coefficient*derivative)
    constant=float(all(self_channels))*(j+1) if not subtract_self else 0.;divisor=j+1 if normalize else 1.;result=(fsum(values)+constant)/divisor
    return compose(result,tuple(arguments.values()),tuple(fsum(partials[key])/divisor for key in arguments))

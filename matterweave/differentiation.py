"""Scalar analytic chain-rule derivatives for native many-body energies."""

import math


class Scalar:
    """A value with local partial derivatives, accumulated in reverse order."""

    __slots__ = ('value','parents','gradient','tape')

    def __init__(self,value,tape,parents=()):
        self.value,self.parents,self.gradient,self.tape = value,parents,0.,tape
        tape.append(self)

    def unary(self,result,derivative):
        return Scalar(result,self.tape,((self,derivative),))

    def __add__(self,other):
        if isinstance(other,Scalar):
            return Scalar(self.value+other.value,self.tape,((self,1.),(other,1.)))
        return self if other == 0. else self.unary(self.value+other,1.)

    __radd__ = __add__

    def __neg__(self):
        return self.unary(-self.value,-1.)

    def __sub__(self,other):
        return self+-other

    def __rsub__(self,other):
        return -self+other

    def __mul__(self,other):
        if isinstance(other,Scalar):
            return Scalar(self.value*other.value,self.tape,((self,other.value),(other,self.value)))
        if other == 0.:
            return 0.
        return self if other == 1. else self.unary(self.value*other,other)

    __rmul__ = __mul__

    def __truediv__(self,other):
        if isinstance(other,Scalar):
            return Scalar(self.value/other.value,self.tape,
                ((self,1./other.value),(other,-self.value/(other.value*other.value))))
        return self*(1./other)

    def __rtruediv__(self,other):
        return self.unary(other/self.value,-other/(self.value*self.value))

    def __pow__(self,power):
        result = self.value**power
        return self.unary(result,power*self.value**(power-1.))


def value(x):
    return x.value if isinstance(x,Scalar) else x


def compose(result,arguments,partials):
    parents = tuple((x,d) for x,d in zip(arguments,partials) if isinstance(x,Scalar))
    return Scalar(result,parents[0][0].tape,parents) if parents else result


def exp(x):
    result = math.exp(value(x))
    return x.unary(result,result) if isinstance(x,Scalar) else result


def sqrt(x):
    result = math.sqrt(value(x))
    return x.unary(result,.5/result) if isinstance(x,Scalar) else result


def clamp(x,lo,hi):
    return lo if value(x) < lo else hi if value(x) > hi else x


def switch(x,lo,hi,*,cubic=False):
    t = (value(x)-lo)/(hi-lo)
    if t <= 0.:
        return 1.
    if t >= 1.:
        return 0.
    if cubic:
        result,derivative = 1.-t*t*(3.-2.*t),6.*(t*t-t)/(hi-lo)
    else:
        result = .5*(1.+math.cos(math.pi*t))
        derivative = -.5*math.pi*math.sin(math.pi*t)/(hi-lo)
    return compose(result,(x,),(derivative,))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def reverse(energy):
    if not isinstance(energy,Scalar):
        return
    energy.gradient = 1.
    for node in reversed(energy.tape):
        if node.gradient:
            for parent,partial in node.parents:
                parent.gradient += node.gradient*partial

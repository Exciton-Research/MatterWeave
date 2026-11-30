"""Stable restricted and normalized exponential angular energies."""

from math import cos,exp,expm1,pi,sin


def restricted(phi,k,target):
    """Energy and negative angular derivative, including removable limits."""
    c,s=cos(phi),sin(phi)
    if phi==0. or abs(phi)==pi:
        if (phi==0. and target==0.) or (abs(phi)==pi and abs(target)==pi):return 0.,0.
        raise ValueError('restricted angular energy has a pole at zero or pi')
    if target==0.:
        t=sin(phi/2)/cos(phi/2)
        return k*t*t,-k*t/(cos(phi/2)**2)
    if abs(target)==pi:
        t=cos(phi/2)/sin(phi/2)
        return k*t*t,k*t/(sin(phi/2)**2)
    difference=-2*sin((phi+target)/2)*sin((phi-target)/2)
    ratio=difference/s
    return k*ratio*ratio,2*k*ratio*(1+c*ratio/s)


def cosine_exponential(delta,depth,shape):
    """Energy and amplitude K such that negative angular derivative=-K*sin(delta)."""
    b=cos(delta/2)**2;gap=sin(delta/2)**2
    if not shape:return -depth*b,.5*depth
    if shape>0:
        weight=exp(-shape*gap)/(-expm1(-shape))
        return -depth*weight*(-expm1(-shape*b)),.5*depth*shape*weight
    denominator=expm1(shape);weight=exp(shape*b)/denominator
    return -depth*expm1(shape*b)/denominator,.5*depth*shape*weight

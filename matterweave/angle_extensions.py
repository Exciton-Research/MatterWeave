"""Periodic, shifted, exponential and restricted typed bending laws."""

from dataclasses import dataclass
from math import atan2,cos,isfinite,pi,sin,sqrt
from numbers import Integral

from .angle_models import _AngleLaw,_TypedAngles
from .angular_kernels import cosine_exponential
from .interactions import _number
from .potentials import HarmonicAngles


class _ExtendedAngleLaw(_AngleLaw):
    def __init__(self,angles,*parameters):
        self.angles=HarmonicAngles(angles,1.,pi).angles
        count=3 if self.form in ('periodic','exponential') else 2
        if len(parameters)!=count:raise ValueError('invalid '+self.form+' angle coefficient count')
        for value in parameters:_number(value,'angle coefficient')
        if self.form=='periodic':
            _,b,n=parameters
            if not isinstance(b,Integral) or b not in (-1,1) or not isinstance(n,Integral) or n<1:
                raise ValueError('periodic angles need integer sign -1/+1 and positive integer multiplicity')
            self.parameters=(float(parameters[0]),int(b),int(n))
        else:
            if not 0<=parameters[1]<=pi:raise ValueError('equilibrium angle must be between zero and pi radians')
            self.parameters=tuple(map(float,parameters))

    def radial(self,c,s):
        strength=self.parameters[0]
        if not strength:return 0.,0.
        if self.form=='periodic':
            _,b,n=self.parameters;parity=b*(-1 if n%2 else 1)
            previous,value=1.,c;dprevious,derivative=0.,1.
            for _ in range(2,n+1):
                previous,value,dprevious,derivative=value,2*c*value-previous,derivative,2*value+2*c*derivative-dprevious
            scale=2*(strength/n/n)
            return scale*(1-parity*value),-scale*parity*derivative
        target=self.parameters[1];theta=atan2(s,c)
        if self.form=='restricted':
            if not s:
                if c==1. and target==0.:return 0.,-strength/2
                if c==-1. and target==pi:return 0.,strength/2
                raise ValueError('restricted angle has a pole at zero or pi')
            # Recover both half angles from the accurately resolved sine,
            # including when the cosine has rounded to +/-1.
            if c>=0.:
                ch=sqrt((1+c)/2);sh=s/(2*ch)
            else:
                sh=sqrt((1-c)/2);ch=s/(2*sh)
            st,ct=(0.,1.) if target==0. else (1.,0.) if target==pi else (sin(target/2),cos(target/2))
            difference=-2*(sh*ct+ch*st)*(sh*ct-ch*st)
            ratio=difference/s
            return strength*ratio*ratio,2*strength*(ratio/s)*(1+c*ratio/s)
        shape=self.parameters[2] if self.form=='exponential' else 0.
        energy,amplitude=cosine_exponential(theta-target,strength,shape)
        if target in (0.,pi):return energy,-amplitude*(1 if target==0. else -1)
        if not s:
            if not amplitude:return energy,0.
            raise ValueError('shifted angle force is undefined for collinear arms away from an endpoint target')
        return energy,-amplitude*sin(theta-target)/s

    def _evaluate(self,state,tally):
        try:result=super()._evaluate(state,tally)
        except (OverflowError,ZeroDivisionError) as exc:raise ValueError('angle energy or force exceeds the finite range') from exc
        if not isfinite(result.energy) or not all(isfinite(f) for row in result.forces for f in row):
            raise ValueError('angle energy or force exceeds the finite range')
        return result


class _Periodic(_ExtendedAngleLaw):form='periodic'
class _Shift(_ExtendedAngleLaw):form='shift'
class _Exponential(_ExtendedAngleLaw):form='exponential'
class _Restricted(_ExtendedAngleLaw):form='restricted'


@dataclass(frozen=True)
class CosinePeriodicAngles(_TypedAngles):
    """Coefficients (type,C,B,n), E=2*C/n^2*(1-B*(-1)^n*cos(n*theta))."""
    angles: tuple
    coefficients: tuple
    law=_Periodic


@dataclass(frozen=True)
class CosineShiftAngles(_TypedAngles):
    """Coefficients (type,Umin,theta0), E=-Umin/2*(1+cos(theta-theta0))."""
    angles: tuple
    coefficients: tuple
    law=_Shift


@dataclass(frozen=True)
class CosineShiftExpAngles(_TypedAngles):
    """Coefficients (type,Umin,theta0,a), exact normalized exponential well."""
    angles: tuple
    coefficients: tuple
    law=_Exponential


@dataclass(frozen=True)
class CosineSquaredRestrictedAngles(_TypedAngles):
    """Coefficients (type,K,theta0), E=K*(cos(theta)-cos(theta0))^2/sin(theta)^2."""
    angles: tuple
    coefficients: tuple
    law=_Restricted

"""Quartic/MM3 bending and real-frequency simple Fourier angles."""

from dataclasses import dataclass
from math import atan2,cos,isfinite,pi,sin

from .angle_models import _AngleLaw,_TypedAngles
from .interactions import _number
from .potentials import HarmonicAngles


def _sinc(x):
    if abs(x)<1e-4:
        square=x*x
        return 1-square/6+square*square/120
    return sin(x)/x


class _BendingLaw(_AngleLaw):
    def __init__(self,angles,*parameters):
        self.angles=HarmonicAngles(angles,1.,pi).angles
        count={'quartic':4,'mm3':2,'simple_fourier':3}[self.form]
        if len(parameters)!=count:raise ValueError('invalid '+self.form+' angle coefficient count')
        for value in parameters:_number(value,'bending coefficient')
        self.parameters=tuple(map(float,parameters))

    def angular(self,theta):
        """Energy and its first two derivatives with respect to radians."""
        if self.form=='quartic':
            target,k2,k3,k4=self.parameters;d=theta-target
            return d*d*(k2+d*(k3+d*k4)),d*(2*k2+d*(3*k3+4*k4*d)),2*k2+d*(6*k3+12*k4*d)
        if self.form=='mm3':
            k,target=self.parameters;d=theta-target
            # Integrate the actual pinned-source force polynomial. Its printed
            # energy uses a different fifth-order coefficient (audited separately).
            energy=k*d*d*(1+d*(-2*1.203211/3+d*(.367674/2+d*(-2*.3239159/5+d*.711270/3))))
            derivative=2*k*d*(1+d*(-1.203211+d*(.367674+d*(-.3239159+d*.711270))))
            curvature=2*k*(1+d*(-2*1.203211+d*(3*.367674+d*(-4*.3239159+d*5*.711270))))
            return energy,derivative,curvature
        k,c,n=self.parameters;phase=n*theta
        return k*(1+c*cos(phase)),-k*c*n*sin(phase),-k*c*n*n*cos(phase)

    def radial(self,c,s):
        try:
            if self.form=='simple_fourier':
                k,coefficient,frequency=self.parameters;n=abs(frequency)
                if not k:return 0.,0.
                if not coefficient or not n:return k*(1+coefficient),0.
                integer=n.is_integer()
                if not s and c<0. and not integer:
                    raise ValueError('fractional Fourier angle has an undefined force at collinear pi')
                if c>=0. or integer:
                    angle=atan2(s,abs(c));phase=n*angle
                    parity=1. if c>=0. or int(n)%2==0 else -1.
                    ratio=n*_sinc(phase)/_sinc(angle)
                    if c<0.:ratio*=-parity
                    derivative=(k*coefficient*n)*ratio
                    amplitude=coefficient*parity
                else:
                    phase=n*atan2(s,c);amplitude=coefficient
                    derivative=(k*coefficient*n)*sin(phase)/s
                # Factor the small energy at cosine extrema instead of
                # subtracting two nearly equal terms when coefficient is +/-1.
                if cos(phase)>=0.:
                    energy=k*((1+amplitude)-2*amplitude*sin(phase/2)**2)
                else:
                    energy=k*((1-amplitude)+2*amplitude*cos(phase/2)**2)
            else:
                energy,slope,curvature=self.angular(atan2(s,c))
                if not s:
                    if slope:raise ValueError('polynomial angle force is undefined for collinear arms away from a stationary endpoint')
                    derivative=-c*curvature
                else:derivative=-slope/s
        except (OverflowError,ZeroDivisionError) as exc:
            raise ValueError('bending energy or force exceeds the finite range') from exc
        if not isfinite(energy) or not isfinite(derivative):
            raise ValueError('bending energy or force exceeds the finite range')
        return energy,derivative

    def _evaluate(self,state,tally):
        result=super()._evaluate(state,tally)
        if not isfinite(result.energy) or not all(isfinite(x) for row in result.forces for x in row):
            raise ValueError('bending energy or force exceeds the finite range')
        return result


class _Quartic(_BendingLaw):form='quartic'
class _MM3(_BendingLaw):form='mm3'
class _SimpleFourier(_BendingLaw):form='simple_fourier'


@dataclass(frozen=True)
class QuarticAngles(_TypedAngles):
    """Coefficients (type,theta0,K2,K3,K4); theta0 in radians, no extra half."""
    angles: tuple
    coefficients: tuple
    law=_Quartic


@dataclass(frozen=True)
class MM3Angles(_TypedAngles):
    """Coefficients (type,K,theta0); conservative integral of source MM3 force."""
    angles: tuple
    coefficients: tuple
    law=_MM3


@dataclass(frozen=True)
class SimpleFourierAngles(_TypedAngles):
    """Coefficients (type,K,c,n), E=K*(1+c*cos(n*theta)); real n is supported."""
    angles: tuple
    coefficients: tuple
    law=_SimpleFourier

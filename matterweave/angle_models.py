"""Typed cosine-squared, cosine-delta and Fourier molecular bending laws."""

from dataclasses import dataclass
from math import atan2,cos,hypot,pi,sin

from .core import Evaluation
from .interactions import _number,_Typed,_typed_terms
from .potentials import HarmonicAngles,_VirialPotential
from .pressure import _add_outer


class _AngleLaw(_VirialPotential):
    def __init__(self,angles,*parameters):
        self.angles = HarmonicAngles(angles,1.,pi).angles
        expected = 4 if self.form == 'fourier' else 2
        if len(parameters) != expected:
            raise ValueError(self.form+' requires '+str(expected)+' angle parameters')
        for value in parameters:
            _number(value,'angle coefficient')
        _number(parameters[0],'angle stiffness',nonnegative=True)
        if expected == 2 and not 0 <= parameters[1] <= pi:
            raise ValueError('equilibrium angle must be between zero and pi radians')
        self.parameters = tuple(map(float,parameters))

    def radial(self,c,s):
        k = self.parameters[0]
        if self.form == 'fourier':
            c0,c1,c2 = self.parameters[1:]
            return k*(c0+c1*c+c2*(2*c*c-1)),k*(c1+4*c2*c)
        theta0 = self.parameters[1]
        if self.form == 'cosine_squared':
            delta = c-cos(theta0)
            return k*delta*delta,2*k*delta
        # The cosine-delta energy has a Cartesian cusp at collinear arms
        # unless theta0 is an endpoint or the coefficient is zero.
        if not k:
            return 0.,0.
        if theta0 in (0.,pi):
            sign = 1. if theta0 == 0. else -1.
            return k*(1-sign*c),-k*sign
        if not s:
            raise ValueError('cosine-delta angle force is undefined for collinear arms')
        delta = atan2(s,c)-theta0
        return k*(1-cos(delta)),-k*sin(delta)/s

    def _evaluate(self,state,tally):
        index = {pid:i for i,pid in enumerate(state.ids)}
        forces,energy = [[0.,0.,0.] for _ in state.ids],0.
        for group in self.angles:
            if any(pid not in index for pid in group):
                raise ValueError('unknown molecular angle particle ID')
            i,j,k = (index[pid] for pid in group)
            a,b = state.displacement(i,j),state.displacement(k,j)
            ra,rb = hypot(*a),hypot(*b)
            if not ra or not rb:
                raise ValueError('molecular angle has a zero-length arm')
            u,v = tuple(x/ra for x in a),tuple(x/rb for x in b)
            c = max(-1.,min(1.,sum(x*y for x,y in zip(u,v))))
            s = hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
            value,derivative = self.radial(c,s)
            energy += value
            fi = tuple(-derivative*(y-c*x)/ra for x,y in zip(u,v))
            fk = tuple(-derivative*(x-c*y)/rb for x,y in zip(u,v))
            for axis in range(3):
                forces[i][axis] += fi[axis]
                forces[k][axis] += fk[axis]
                forces[j][axis] -= fi[axis]+fk[axis]
            if tally is not None:
                _add_outer(tally,a,fi)
                _add_outer(tally,b,fk)
        return Evaluation(energy,tuple(map(tuple,forces)))


class _Squared(_AngleLaw):
    form = 'cosine_squared'


class _Delta(_AngleLaw):
    form = 'cosine_delta'


class _Fourier(_AngleLaw):
    form = 'fourier'


class _TypedAngles(_Typed):
    def __post_init__(self):
        topology,coefficients,terms = _typed_terms(self.angles,self.coefficients,3,self.law)
        object.__setattr__(self,'angles',topology)
        object.__setattr__(self,'coefficients',coefficients)
        object.__setattr__(self,'_terms',terms)


@dataclass(frozen=True)
class CosineSquaredAngles(_TypedAngles):
    """Rows (i,j,k,type); coefficients (type,K,theta0); E=K*(cos-cos0)^2."""
    angles: tuple
    coefficients: tuple
    law = _Squared


@dataclass(frozen=True)
class CosineDeltaAngles(_TypedAngles):
    """Rows (i,j,k,type); coefficients (type,K,theta0); E=K*(1-cos(theta-theta0))."""
    angles: tuple
    coefficients: tuple
    law = _Delta


@dataclass(frozen=True)
class FourierAngles(_TypedAngles):
    """Rows (i,j,k,type); coefficients (type,K,C0,C1,C2); angles in radians."""
    angles: tuple
    coefficients: tuple
    law = _Fourier

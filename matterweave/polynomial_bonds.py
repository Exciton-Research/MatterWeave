"""GROMOS quartic-length bonds and quartic/exponential anharmonic bonds."""

from dataclasses import dataclass
from math import copysign,exp,hypot,isfinite,log

from .core import Evaluation,particle_type
from .interactions import _number,_Typed,_typed_terms
from .potentials import HarmonicBonds,_VirialPotential
from .pressure import _add_outer


class _PolynomialBond(_VirialPotential):
    def __init__(self,bonds,*parameters):
        self.bonds=HarmonicBonds(bonds,1.,1.).bonds
        if len(parameters)!=(2 if self.form=='gromos' else 6):raise ValueError('invalid polynomial bond coefficient count')
        for value in parameters:_number(value,'polynomial bond coefficient')
        self.parameters=tuple(map(float,parameters))
        if self.form=='quartic_exp' and parameters[4] and not parameters[5]:
            raise ValueError('quartic exponential length must be nonzero when its amplitude is active')

    def radial(self,r):
        try:
            if self.form=='gromos':
                k,reference=self.parameters
                if not k:return 0.,0.
                reference=abs(reference);gap=(r-reference)*(r+reference) if r!=reference else 0.
                energy=(k*gap)*gap;force=-4*(k*gap)*r
            else:
                reference,k2,k3,k4,amplitude,length=self.parameters;d=r-reference
                energy=d*d*(k2+d*(k3+d*k4)) if k2 or k3 or k4 else 0.
                force=-d*(2*k2+d*(3*k3+4*d*k4)) if k2 or k3 or k4 else 0.
                if amplitude:
                    exponent=-r/length
                    value=amplitude*exp(exponent) if -700<=exponent<=700 else copysign(exp(log(abs(amplitude))+exponent),amplitude)
                    energy+=value;force+=value/length
        except (OverflowError,ZeroDivisionError) as exc:
            raise ValueError('polynomial bond energy or force exceeds the finite range') from exc
        if not isfinite(energy) or not isfinite(force):raise ValueError('polynomial bond energy or force exceeds the finite range')
        return energy,force

    def _evaluate(self,state,tally):
        indices={pid:i for i,pid in enumerate(state.ids)};forces=[[0.,0.,0.] for _ in state.ids];energy=0.
        for first,second in self.bonds:
            if first not in indices or second not in indices:raise ValueError('unknown polynomial bond particle ID')
            i,j=indices[first],indices[second];delta=state.displacement(i,j);r=hypot(*delta);value,radial=self.radial(r);energy+=value
            if not r and radial:raise ValueError('polynomial bond force is undefined at overlapping centers')
            force=tuple(radial*(x/r) if r else 0. for x in delta)
            for axis in range(3):forces[i][axis]+=force[axis];forces[j][axis]-=force[axis]
            if tally is not None:_add_outer(tally,delta,force)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):raise ValueError('polynomial bond result exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


class _Gromos(_PolynomialBond):form='gromos'
class _QuarticExp(_PolynomialBond):form='quartic_exp'


class _PolynomialBonds(_Typed):
    def __post_init__(self):
        rows=[]
        for row in self.coefficients:
            if not row:raise ValueError('polynomial bond coefficients require a type and parameters')
            for value in row[1:]:_number(value,'polynomial bond coefficient')
            rows.append((particle_type(row[0]),*map(float,row[1:])))
        topology,coefficients,terms=_typed_terms(self.bonds,rows,2,self.law)
        object.__setattr__(self,'bonds',topology);object.__setattr__(self,'coefficients',coefficients);object.__setattr__(self,'_terms',terms)


@dataclass(frozen=True)
class GromosBonds(_PolynomialBonds):
    """Coefficients (type,K,r0), energy K*(r*r-r0*r0)^2, no extra quarter."""
    bonds: tuple
    coefficients: tuple
    law=_Gromos


@dataclass(frozen=True)
class QuarticExponentialBonds(_PolynomialBonds):
    """Coefficients (type,r0,K2,K3,K4,A,B); energy quartic + A*exp(-r/B)."""
    bonds: tuple
    coefficients: tuple
    law=_QuarticExp

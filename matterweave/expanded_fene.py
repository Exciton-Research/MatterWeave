"""Typed shifted FENE polymer bonds with conservative domain checks."""

from dataclasses import dataclass
from math import log1p,sqrt

from .core import Evaluation
from .interactions import FENEBonds,_number,_Typed,_typed_terms
from .potentials import _VirialPotential
from .pressure import _add_outer


class _ExpandedBond(_VirialPotential):
    def __init__(self,bonds,stiffness,maximum,epsilon,sigma,shift):
        base=FENEBonds(bonds,stiffness,maximum,epsilon,sigma)
        self.bonds=base.bonds
        _number(shift,'FENE radial shift')
        self.stiffness,self.maximum,self.epsilon,self.sigma,self.shift=map(float,
            (stiffness,maximum,epsilon,sigma,shift))

    def _evaluate(self,state,tally):
        index={pid:i for i,pid in enumerate(state.ids)}
        forces,energy=[[0.,0.,0.] for _ in state.ids],0.
        for first,second in self.bonds:
            if first not in index or second not in index:
                raise ValueError('unknown expanded FENE bond particle ID')
            i,j=index[first],index[second]
            delta=state.displacement(i,j)
            r=sqrt(sum(x*x for x in delta))
            q=r-self.shift
            ratio=(q/self.maximum)**2
            if ratio>=1:
                raise ValueError('expanded FENE bond reached its maximum shifted extension')
            if not r and (self.shift or self.epsilon):
                raise ValueError('expanded FENE force is undefined at overlapping centers')
            if not q and self.epsilon:
                raise ValueError('expanded FENE repulsive cores overlap at the radial shift')
            energy-=.5*self.stiffness*self.maximum**2*log1p(-ratio)
            radial=-self.stiffness*q/(1-ratio)
            if self.epsilon and q*q<2**(1/3)*self.sigma**2:
                t=(self.sigma/q)**6
                energy+=4*self.epsilon*t*(t-1)+self.epsilon
                radial+=24*self.epsilon*t*(2*t-1)/q
            # The unshifted, nonrepulsive limit has a smooth Cartesian origin.
            addition=tuple(radial*x/r if r else 0. for x in delta)
            for axis,value in enumerate(addition):
                forces[i][axis]+=value
                forces[j][axis]-=value
            if tally is not None:
                _add_outer(tally,delta,addition)
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class ExpandedFENEBonds(_Typed):
    """Topology (i,j,type), coefficients (type,K,R0,epsilon,sigma,shift).

    The FENE and repulsive WCA terms both use q=r-shift. The mathematical
    domain is abs(q)<R0, with q nonzero whenever epsilon is positive.
    """
    bonds: tuple
    coefficients: tuple

    def __post_init__(self):
        topology,coefficients,terms=_typed_terms(self.bonds,self.coefficients,2,_ExpandedBond)
        object.__setattr__(self,'bonds',topology)
        object.__setattr__(self,'coefficients',coefficients)
        object.__setattr__(self,'_terms',terms)

"""Harmonic restraints with separately captured initial lengths for each bond."""

from dataclasses import dataclass
from math import hypot
from numbers import Integral

from .core import particle_type
from .interactions import _number,_Typed
from .polynomial_bonds import _QuarticExp


def _pair(values):
    if len(values)!=2 or any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in values) or values[0]==values[1]:
        raise ValueError('initial bond references require two distinct integer particle IDs')
    return tuple(sorted(map(int,values)))


@dataclass(frozen=True)
class InitialLengthBonds(_Typed):
    """Source harmonic/restrain: coefficients (type,K), U=K*(r-r_initial)^2.

    Reference rows are (i,j,length). Use from_state to capture all lengths
    once; JSON inputs capture from the loaded initial state when omitted.
    """
    bonds: tuple
    coefficients: tuple
    reference_lengths: tuple

    def __post_init__(self):
        parameters={};coefficients=[]
        for row in self.coefficients:
            if len(row)!=2:raise ValueError('initial bond coefficients require type and stiffness')
            label=particle_type(row[0]);_number(row[1],'initial bond stiffness')
            if label in parameters:raise ValueError('duplicate initial bond coefficient type')
            parameters[label]=float(row[1]);coefficients.append((label,parameters[label]))
        lengths={}
        for row in self.reference_lengths:
            if len(row)!=3:raise ValueError('initial bond references require two IDs and length')
            pair=_pair(row[:2]);_number(row[2],'initial bond reference length',nonnegative=True)
            if pair in lengths:raise ValueError('duplicate initial bond reference')
            lengths[pair]=float(row[2])
        topology=[];seen=set();terms=[]
        for row in self.bonds:
            if len(row)!=3:raise ValueError('initial bonds require two particle IDs and a type')
            pair=_pair(row[:2]);label=particle_type(row[2])
            if pair in seen:raise ValueError('duplicate initial bond topology')
            if label not in parameters:raise ValueError('missing initial bond coefficient type')
            if pair not in lengths:raise ValueError('missing captured initial bond length; use from_state')
            seen.add(pair);topology.append((*pair,label))
            terms.append(_QuarticExp((pair,),lengths[pair],parameters[label],0.,0.,0.,0.))
        if seen!=set(lengths):raise ValueError('initial bond references must match the complete bond topology')
        object.__setattr__(self,'bonds',tuple(topology));object.__setattr__(self,'coefficients',tuple(coefficients))
        object.__setattr__(self,'reference_lengths',tuple((*pair,lengths[pair]) for pair in sorted(lengths)))
        object.__setattr__(self,'_terms',tuple(terms))

    @classmethod
    def from_state(cls,state,*,bonds,coefficients):
        bonds=tuple(tuple(row) for row in bonds);lookup={pid:i for i,pid in enumerate(state.ids)};references=[]
        for row in bonds:
            if len(row)!=3:raise ValueError('initial bonds require two particle IDs and a type')
            pair=_pair(row[:2])
            if any(pid not in lookup for pid in pair):raise ValueError('unknown initial bond particle ID')
            references.append((*pair,hypot(*state.displacement(lookup[pair[0]],lookup[pair[1]]))))
        return cls(bonds,coefficients,tuple(references))

"""Polynomial, wrapped, helical and restricted proper torsion laws."""

from dataclasses import dataclass
from math import cos,exp,expm1,fsum,isfinite,pi,remainder,sin
from numbers import Integral
from types import MappingProxyType

from .core import Evaluation,particle_type
from .interactions import _number
from .potentials import _VirialPotential,_torsion
from .pressure import _add_outer


class _ProperDihedrals(_VirialPotential):
    def __post_init__(self):
        parameters={};coefficients=[]
        for row in self.coefficients:
            if len(row)<2:raise ValueError('dihedral coefficients need a type and parameters')
            label=particle_type(row[0]);values=tuple(row[1:])
            if label in parameters:raise ValueError('duplicate dihedral coefficient type')
            for v in values:_number(v,'dihedral coefficient')
            count={'multi':5,'quadratic':2,'helix':3,'restricted':2,'exponential':3}.get(self.form)
            if count is not None and len(values)!=count:raise ValueError('invalid '+self.form+' dihedral coefficient count')
            values=tuple(map(float,values))
            if self.form=='quadratic':
                _number(values[0],'quadratic dihedral stiffness',nonnegative=True)
                values=(values[0],remainder(values[1],2*pi))
            if self.form=='restricted':values=(values[0],remainder(values[1],2*pi))
            if self.form=='exponential':values=(values[0],remainder(values[1],2*pi),values[2])
            parameters[label]=values;coefficients.append((label,*values))
        topology=[];seen=set()
        for row in self.dihedrals:
            if len(row)!=5:raise ValueError('typed dihedrals need four particle IDs and a type')
            group=tuple(row[:4]);label=particle_type(row[-1])
            if len(set(group))!=4 or any(isinstance(i,bool) or not isinstance(i,Integral) for i in group):
                raise ValueError('dihedrals need four distinct integer particle IDs')
            group=tuple(map(int,group));group=min(group,group[::-1])
            if label not in parameters:raise ValueError('missing dihedral coefficients')
            if (group,label) in seen:raise ValueError('duplicate typed dihedral')
            seen.add((group,label));topology.append((*group,label))
        object.__setattr__(self,'dihedrals',tuple(topology));object.__setattr__(self,'coefficients',tuple(coefficients))
        object.__setattr__(self,'_parameters',MappingProxyType(parameters))

    def _constant(self,values):
        if self.form in ('multi','polynomial'):
            return values[0] if not any(values[1:]) else None
        return 0. if not any(values) or (self.form!='helix' and not values[0]) else None

    def _law(self,phi,values):
        c,s=cos(phi),sin(phi)
        if self.form in ('multi','polynomial'):
            energy,derivative=values[-1],0.
            for coefficient in reversed(values[:-1]):derivative=derivative*c+energy;energy=energy*c+coefficient
            return energy,s*derivative
        if self.form=='quadratic':
            k,target=values;difference=remainder(phi-target,2*pi)
            if abs(difference)==pi:raise ValueError('quadratic dihedral force is undefined opposite its target')
            return k*difference*difference,-2*k*difference
        if self.form=='helix':
            a,b,d=values
            return a*(1-c)+b*(1+cos(3*phi))+d*(1+cos(phi+pi/4)), -a*s+3*b*sin(3*phi)+d*sin(phi+pi/4)
        if self.form=='restricted':
            k,target=values
            if phi==0. or abs(phi)==pi:
                if (phi==0. and target==0.) or (abs(phi)==pi and abs(target)==pi):return 0.,0.
                raise ValueError('restricted dihedral has a pole at zero or pi')
            # Half angles preserve the removable equilibrium limits.
            if target==0.:
                t=sin(phi/2)/cos(phi/2)
                return k*t*t,-k*t/(cos(phi/2)**2)
            if abs(target)==pi:
                t=cos(phi/2)/sin(phi/2)
                return k*t*t,k*t/(sin(phi/2)**2)
            difference=-2*sin((phi+target)/2)*sin((phi-target)/2)
            ratio=difference/s
            return k*ratio*ratio,2*k*ratio*(1+c*ratio/s)
        depth,target,shape=values;delta=remainder(phi-target,2*pi)
        b=cos(delta/2)**2;gap=sin(delta/2)**2
        if not shape:return -depth*b,-.5*depth*sin(delta)
        if shape>0:
            weight=exp(-shape*gap)/(-expm1(-shape))
            return -depth*weight*(-expm1(-shape*b)),-.5*depth*shape*weight*sin(delta)
        denominator=expm1(shape);weight=exp(shape*b)/denominator
        return -depth*expm1(shape*b)/denominator,-.5*depth*shape*weight*sin(delta)

    def _evaluate(self,state,tally):
        index={pid:i for i,pid in enumerate(state.ids)};energies=[];forces=[[0.,0.,0.] for _ in state.ids]
        for row in self.dihedrals:
            try:indices=tuple(index[pid] for pid in row[:4])
            except KeyError as exc:raise ValueError('unknown dihedral particle ID') from exc
            values=self._parameters[row[-1]];constant=self._constant(values)
            if constant is not None:energies.append(constant);continue
            i,j,k,l=indices;left,axis,right=state.displacement(i,j),state.displacement(k,j),state.displacement(l,k)
            try:energy,additions=_torsion(left,axis,right,(),law=lambda phi:self._law(phi,values))
            except OverflowError as exc:raise ValueError('dihedral energy or force exceeds the finite range') from exc
            energies.append(energy)
            for particle,addition in zip(indices,additions):
                for a,f in enumerate(addition):forces[particle][a]+=f
            if tally is not None:
                _add_outer(tally,left,additions[0]);_add_outer(tally,axis,additions[2])
                _add_outer(tally,tuple(a+b for a,b in zip(axis,right)),additions[3])
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(f) for row in forces for f in row):
            raise ValueError('dihedral energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class MultiHarmonicDihedrals(_ProperDihedrals):
    """Coefficients (type,A0,A1,A2,A3,A4), E=sum(Ai*cos(phi)**i)."""
    dihedrals: tuple
    coefficients: tuple
    form='multi'


@dataclass(frozen=True)
class NHarmonicDihedrals(_ProperDihedrals):
    """Coefficients (type,A0,...,An), polynomial degree inferred from row."""
    dihedrals: tuple
    coefficients: tuple
    form='polynomial'


@dataclass(frozen=True)
class QuadraticDihedrals(_ProperDihedrals):
    """Coefficients (type,K,phi0), E=K*wrap(phi-phi0)**2, radians."""
    dihedrals: tuple
    coefficients: tuple
    form='quadratic'


@dataclass(frozen=True)
class HelixDihedrals(_ProperDihedrals):
    """Coefficients (type,A,B,C), E=A*(1-cos(phi))+B*(1+cos(3phi))+C*(1+cos(phi+pi/4))."""
    dihedrals: tuple
    coefficients: tuple
    form='helix'


@dataclass(frozen=True)
class CosineSquaredRestrictedDihedrals(_ProperDihedrals):
    """Coefficients (type,K,phi0), E=K*(cos(phi)-cos(phi0))**2/sin(phi)**2."""
    dihedrals: tuple
    coefficients: tuple
    form='restricted'


@dataclass(frozen=True)
class CosineShiftExpDihedrals(_ProperDihedrals):
    """Coefficients (type,Umin,phi0,a), normalized exponential cosine well."""
    dihedrals: tuple
    coefficients: tuple
    form='exponential'

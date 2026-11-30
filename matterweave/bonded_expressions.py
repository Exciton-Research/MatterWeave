"""User-defined bonded energies with analytic scalar-expression derivatives."""

from dataclasses import dataclass
from math import atan2,fsum,hypot,isfinite,pi
from numbers import Integral
from types import MappingProxyType

from .core import Evaluation,particle_type
from .expressions import RadialExpression
from .interactions import _number
from .potentials import _VirialPotential,_cross,_torsion
from .pressure import _add_outer


class _BondedExpression(_VirialPotential):
    def __post_init__(self):
        if type(self.auto_offset) is not bool:raise ValueError('expression auto_offset must be true or false')
        dummy=RadialExpression('0',self.parameters,coordinate=self.coordinate)
        parameters=dummy.parameters;formulas={};coefficients=[]
        for row in self.coefficients:
            count=2 if self.arity==4 else 3
            if len(row)!=count:raise ValueError('invalid bonded expression coefficient row')
            label=particle_type(row[0])
            if label in formulas:raise ValueError('duplicate expression coefficient type')
            reference=0. if self.arity==4 else row[1]
            _number(reference,'expression reference coordinate')
            expression=row[-1];formula=RadialExpression(expression,parameters,coordinate=self.coordinate)
            if any(op=='rc' for op,args in formula.instructions):raise ValueError('bonded expressions have no rc cutoff variable')
            offset=formula.at(0.,0.,differentiate=False)[0] if self.auto_offset else 0.
            constant=not any(op=='r' for op,args in formula.instructions)
            formulas[label]=(float(reference),formula,offset,constant)
            coefficients.append((label,expression) if self.arity==4 else (label,float(reference),expression))
        topology=[];seen=set()
        for row in getattr(self,self.topology):
            if len(row)!=self.arity+1:raise ValueError('expression topology requires particle IDs followed by a type')
            group=tuple(row[:-1]);label=particle_type(row[-1])
            if len(set(group))!=self.arity or any(isinstance(i,bool) or not isinstance(i,Integral) for i in group):
                raise ValueError('expression topology requires distinct integer particle IDs')
            group=tuple(map(int,group));group=min(group,group[::-1])
            if label not in formulas:raise ValueError('missing expression coefficients')
            if group in seen:raise ValueError('duplicate expression topology')
            seen.add(group);topology.append((*group,label))
        object.__setattr__(self,self.topology,tuple(topology));object.__setattr__(self,'coefficients',tuple(coefficients))
        object.__setattr__(self,'parameters',parameters);object.__setattr__(self,'_formulas',MappingProxyType(formulas))

    def _evaluate(self,state,tally):
        index={pid:i for i,pid in enumerate(state.ids)};forces=[[0.,0.,0.] for _ in state.ids];energies=[]
        for row in getattr(self,self.topology):
            try:indices=tuple(index[pid] for pid in row[:-1])
            except KeyError as exc:raise ValueError('unknown expression particle ID') from exc
            reference,formula,offset,constant=self._formulas[row[-1]]
            if constant:
                energies.append(formula.at(0.,0.,differentiate=False)[0]-offset);continue
            if self.arity==2:
                i,j=indices;arm=state.displacement(i,j);radius=hypot(*arm)
                energy,derivative=formula.at(radius-reference,0.)
                if not radius and derivative:raise ValueError('expression bond force is undefined at overlapping centers')
                first=tuple(-derivative*v/radius if radius else 0. for v in arm)
                additions=(first,tuple(-v for v in first))
                if tally is not None:_add_outer(tally,arm,first)
            elif self.arity==3:
                i,j,k=indices;first,second=state.displacement(i,j),state.displacement(k,j)
                ra,rb=hypot(*first),hypot(*second)
                if not ra or not rb:raise ValueError('expression angle requires nonzero arms')
                u,v=tuple(a/ra for a in first),tuple(a/rb for a in second)
                normal=_cross(u,v);sine=hypot(*normal);cosine=fsum(a*b for a,b in zip(u,v))
                theta=atan2(sine,cosine);energy,derivative=formula.at(theta-reference,0.)
                if not sine:
                    if derivative:raise ValueError('expression angle force is undefined for collinear arms')
                    a=b=(0.,)*3
                else:
                    normal=tuple(x/sine for x in normal)
                    a=tuple(-derivative*x/ra for x in _cross(u,normal))
                    b=tuple(-derivative*x/rb for x in _cross(normal,v))
                additions=(a,tuple(-x-y for x,y in zip(a,b)),b)
                if tally is not None:_add_outer(tally,first,a);_add_outer(tally,second,b)
            else:
                i,j,k,l=indices;first,axis,last=state.displacement(i,j),state.displacement(k,j),state.displacement(l,k)
                def law(phi):
                    # Source Lepton dihedrals use the positive 0..2*pi branch.
                    value,slope=formula.at(phi+2*pi if phi<0 else phi,0.)
                    return value,-slope
                energy,additions=_torsion(first,axis,last,(),law=law)
                if tally is not None:
                    _add_outer(tally,first,additions[0]);_add_outer(tally,axis,additions[2])
                    _add_outer(tally,tuple(a+b for a,b in zip(axis,last)),additions[3])
            energies.append(energy-offset)
            for particle,addition in zip(indices,additions):
                for a,f in enumerate(addition):forces[particle][a]+=f
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(f) for row in forces for f in row):
            raise ValueError('bonded expression energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class ExpressionBonds(_BondedExpression):
    """Rows (i,j,type); coefficients (type,r0,formula), coordinate r=distance-r0."""
    bonds: tuple
    coefficients: tuple
    parameters: tuple = ()
    auto_offset: bool = True
    topology='bonds'
    coordinate='r'
    arity=2


@dataclass(frozen=True)
class ExpressionAngles(_BondedExpression):
    """Rows (i,j,k,type); coefficients (type,theta0,formula), relative radians."""
    angles: tuple
    coefficients: tuple
    parameters: tuple = ()
    auto_offset: bool = True
    topology='angles'
    coordinate='theta'
    arity=3


@dataclass(frozen=True)
class ExpressionDihedrals(_BondedExpression):
    """Rows (i,j,k,l,type); coefficients (type,formula), phi in [0,2*pi)."""
    dihedrals: tuple
    coefficients: tuple
    parameters: tuple = ()
    auto_offset=False
    topology='dihedrals'
    coordinate='phi'
    arity=4

"""Typed topology whose bonded energies, forces and virials are identically zero."""

from dataclasses import dataclass

from .core import Evaluation,particle_type
from .interactions import _Typed,_typed_terms


def _prepare(model,name,arity,reference):
    def validate(rows,*parameters):
        if len(parameters)>(1 if reference else 0):raise ValueError('zero topology has too many reference coefficients')
        for row in rows:
            if len(set(row))!=arity:raise ValueError('zero topology requires distinct particle IDs')
        return None
    topology,coefficients,_=_typed_terms(getattr(model,name),model.coefficients,arity,validate)
    object.__setattr__(model,name,topology);object.__setattr__(model,'coefficients',coefficients)


class _ZeroTopology(_Typed):
    def _evaluate(self,state,tally):
        available=set(state.ids)
        for row in getattr(self,self.topology_name):
            if not set(row[:-1]).issubset(available):raise ValueError('zero topology contains unknown particle IDs')
        return Evaluation(0.,((0.,0.,0.),)*len(state.ids))

    def _reference(self,label):
        label=particle_type(label)
        for row in self.coefficients:
            if row[0]==label:return row[1] if len(row)==2 else 0.
        raise ValueError('zero topology has no coefficients for this type')


@dataclass(frozen=True)
class ZeroBonds(_ZeroTopology):
    """Rows (i,j,type); optional reference distance per coefficient type."""
    bonds: tuple
    coefficients: tuple
    topology_name='bonds'

    def __post_init__(self):_prepare(self,'bonds',2,True)

    def equilibrium_distance(self,label):return self._reference(label)


@dataclass(frozen=True)
class ZeroAngles(_ZeroTopology):
    """Rows (i,j,k,type); optional reference angle in radians per type."""
    angles: tuple
    coefficients: tuple
    topology_name='angles'

    def __post_init__(self):_prepare(self,'angles',3,True)

    def equilibrium_angle(self,label):return self._reference(label)


@dataclass(frozen=True)
class ZeroDihedrals(_ZeroTopology):
    """Rows (i,j,k,l,type); coefficient rows contain only the type."""
    dihedrals: tuple
    coefficients: tuple
    topology_name='dihedrals'

    def __post_init__(self):_prepare(self,'dihedrals',4,False)


@dataclass(frozen=True)
class ZeroImpropers(_ZeroTopology):
    """Rows (i,j,k,l,type); coefficient rows contain only the type."""
    impropers: tuple
    coefficients: tuple
    topology_name='impropers'

    def __post_init__(self):_prepare(self,'impropers',4,False)

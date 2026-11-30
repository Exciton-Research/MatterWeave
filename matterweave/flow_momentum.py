"""Ordered mass-weighted force correction for conserved group flow momentum."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from numbers import Integral

from .core import Evaluation
from .force_override import _forces
from .structure import _positive_integer


def _float(value,quantity):
    try:return float(value)
    except OverflowError as exc:raise ValueError('flow momentum '+quantity+' exceeds the finite range') from exc


@dataclass(frozen=True)
class FlowMomentumResponse:
    forces: tuple
    ids: tuple
    original_force: tuple
    applied_acceleration: tuple
    applied_force: tuple
    resulting_force: tuple
    mechanical_power_change: float


@dataclass(frozen=True)
class FlowMomentumConstraint:
    """Remove selected net forces using one common group acceleration.

    F_i <- F_i - (m_i/sum(m_j))*sum(F_j) in the enabled directions.
    Only preceding forces are corrected; intrinsic torques are preserved.
    """
    directions: tuple = (True,True,True)
    particles: tuple = None
    max_atoms: int = 1000000
    force_modifier=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        try:directions=tuple(islice(iter(self.directions),4))
        except TypeError as exc:raise ValueError('flow momentum needs three direction flags') from exc
        if len(directions)!=3 or any(not isinstance(v,Integral) or v not in (0,1) for v in directions):raise ValueError('flow momentum direction flags must be three booleans or integer zero/one values')
        limit=_positive_integer(self.max_atoms,'max_atoms');ids=self.particles
        if ids is not None:
            try:ids=tuple(islice(iter(ids),limit+1))
            except TypeError as exc:raise ValueError('flow momentum particles need integer IDs') from exc
            if len(ids)>limit or any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=len(ids):raise ValueError('flow momentum particles need distinct integer IDs within max_atoms')
            ids=tuple(sorted(map(int,ids)))
        object.__setattr__(self,'directions',tuple(map(bool,directions)));object.__setattr__(self,'particles',ids);object.__setattr__(self,'max_atoms',limit)

    def _arrays(self,state,forces):
        if len(state.ids)>self.max_atoms:raise ValueError('flow momentum owner count exceeds max_atoms')
        lookup={pid:i for i,pid in enumerate(state.ids)};ids=tuple(sorted(state.ids)) if self.particles is None else self.particles
        if any(pid not in lookup for pid in ids):raise ValueError('flow momentum group contains missing particle IDs')
        indices=tuple(lookup[pid] for pid in ids);old=_forces(forces,len(state.ids));totals=tuple(sum((Fraction(old[i][k]) for i in indices),Fraction(0)) for k in range(3));mass=sum((Fraction(float(state.masses[i])) for i in indices),Fraction(0));acceleration=tuple(-total/mass if flag and mass else Fraction(0) for total,flag in zip(totals,self.directions));new=list(old)
        for i in indices:new[i]=tuple(_float(Fraction(f)+Fraction(float(state.masses[i]))*a,'force') if flag else f for f,a,flag in zip(old[i],acceleration,self.directions))
        return old,tuple(new),indices,totals,acceleration

    def apply(self,state,forces=None):
        old,new,indices,totals,acceleration=self._arrays(state,forces);after=tuple(sum((Fraction(new[i][k]) for i in indices),Fraction(0)) for k in range(3));applied=tuple(a-b for a,b in zip(after,totals));power=sum(((Fraction(a)-Fraction(b))*Fraction(float(v)) for i in indices for a,b,v in zip(new[i],old[i],state.velocities[i])),Fraction(0))
        return FlowMomentumResponse(new,tuple(state.ids[i] for i in indices),tuple(_float(v,'original force') for v in totals),tuple(_float(v,'acceleration') for v in acceleration),tuple(_float(v,'applied force') for v in applied),tuple(_float(v,'resulting force') for v in after),_float(power,'mechanical power change'))

    def _modify_forces(self,state,forces,torques):return self._arrays(state,forces)[1],torques

    def evaluate(self,state):return Evaluation(0.,self._arrays(state,None)[1])

    def evaluate_with_virial(self,state):return Evaluation(0.,self._arrays(state,None)[1],(0.,)*6)

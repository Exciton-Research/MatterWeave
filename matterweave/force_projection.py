"""Ordered line/plane force projections with exact directional ratios."""

from dataclasses import dataclass,field
from fractions import Fraction
from itertools import islice

from .core import Evaluation
from .cundall_damping import _rounded as _products
from .force_override import _forces
from .gyration_spring import _particles
from .interactions import _number
from .structure import _positive_integer


def _rounded(terms,quantity):return _products(terms,quantity,prefix='force projection')


def _value(exact):
    try:return float(exact)
    except OverflowError as exc:raise ValueError('projected force is not representable') from exc


@dataclass(frozen=True)
class ForceProjectionResponse:
    """Projected arrays, selected IDs, original/resulting totals and work."""
    forces: tuple
    ids: tuple
    original_force: tuple
    resulting_force: tuple
    force_change: tuple
    mechanical_power_change: float
    direction: tuple
    mode: str


@dataclass(frozen=True)
class ForceProjection:
    """Keep force along direction (line), or perpendicular to it (plane).

    The direction is a finite nonzero vector; it need not be normalized.
    This changes preceding forces in an ordered native sequence and leaves
    later forces and all intrinsic torques unchanged. Positions and
    velocities are not projected by this force operation.
    """
    direction: tuple
    mode: str = 'line'
    particles: tuple = None
    max_atoms: int = 1000000
    max_operations: int = 20000000
    _direction: object = field(init=False,repr=False,compare=False)
    _squared: object = field(init=False,repr=False,compare=False)

    dynamics_only=True
    velocity_dependent=True
    force_modifier=True

    def __post_init__(self):
        try:direction=tuple(islice(iter(self.direction),4))
        except TypeError as exc:raise ValueError('force projection requires three direction components') from exc
        if len(direction)!=3:raise ValueError('force projection requires three direction components')
        for value in direction:_number(value,'projection direction')
        if self.mode not in ('line','plane'):raise ValueError('force projection mode must be line or plane')
        direction=tuple(map(float,direction))
        if not any(direction):raise ValueError('force projection direction must be nonzero')
        exact=tuple(map(Fraction,direction));limit=_positive_integer(self.max_atoms,'max_atoms');object.__setattr__(self,'direction',direction);object.__setattr__(self,'_direction',exact);object.__setattr__(self,'_squared',sum(v*v for v in exact));object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'max_operations',_positive_integer(self.max_operations,'max_operations'));object.__setattr__(self,'particles',_particles(self.particles,limit))

    def _arrays(self,state,forces):
        if len(state.ids)>self.max_atoms:raise ValueError('force projection particle count exceeds max_atoms')
        selected=set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):raise ValueError('force projection selection contains missing particle IDs')
        if 18*len(selected)>self.max_operations:raise ValueError('force projection work exceeds max_operations')
        old=_forces(forces,len(state.ids));new=list(old);indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
        for i in indices:
            original=tuple(Fraction(float(v)) for v in old[i]);ratio=sum(f*d for f,d in zip(original,self._direction))/self._squared;along=tuple(d*ratio for d in self._direction);new[i]=tuple(_value(a if self.mode=='line' else f-a) for f,a in zip(original,along))
        return old,tuple(new),indices

    def apply(self,state,forces=None):
        """Return projected arrays and explicit extensive power diagnostics."""
        old,new,indices=self._arrays(state,forces);before=tuple(_rounded(((old[i][k],) for i in indices),'original force') for k in range(3));after=tuple(_rounded(((new[i][k],) for i in indices),'resulting force') for k in range(3));change=tuple(_rounded((values for i in indices for values in ((new[i][k],),(-old[i][k],))),'force change') for k in range(3));power=_rounded((values for i in indices for a,b,v in zip(new[i],old[i],state.velocities[i]) for values in ((a,v),(-b,v))),'mechanical power change')
        return ForceProjectionResponse(new,tuple(state.ids[i] for i in indices),before,after,change,power,self.direction,self.mode)

    def _modify_forces(self,state,forces,torques):
        old,new,indices=self._arrays(state,forces)
        return new,torques

    def evaluate(self,state):
        old,new,indices=self._arrays(state,None)
        return Evaluation(0.,new)

    def evaluate_with_virial(self,state):
        old,new,indices=self._arrays(state,None)
        return Evaluation(0.,new,(0.,)*6)


def project_forces(state,forces,direction,*,mode='line',**options):
    """Apply one explicit line/plane force projection and retain diagnostics."""
    return ForceProjection(direction,mode=mode,**options).apply(state,forces)

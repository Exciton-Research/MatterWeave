"""Outside-only harmonic restraints with optional reference truncation."""

from dataclasses import dataclass
from math import isfinite

from .interactions import _number
from .walls import _PlanarGeometry


@dataclass(frozen=True)
class OutsideHarmonicWall(_PlanarGeometry):
    """Zero inside a plane, epsilon*penetration^2 outside.

    An optional cutoff reproduces the reference's finite outside band,
    including its discontinuous drop to zero at the outer band edge.
    """

    face: str = 'zlo'
    position: float = 0.
    epsilon: float = 1.
    cutoff: float = None
    particles: tuple = None
    virial_mode: str = 'wall'
    allow_periodic: bool = False
    cutoff_mode = 'none'
    _allow_exterior = True

    def __post_init__(self):
        self._validate_geometry()
        _number(self.epsilon,'outside wall strength',nonnegative=True)
        object.__setattr__(self,'epsilon',float(self.epsilon))
        if self.cutoff is not None:
            _number(self.cutoff,'outside wall cutoff',positive=True)
            object.__setattr__(self,'cutoff',float(self.cutoff))

    def _traction_distance(self,distance):
        # The reference tallies the unsigned outside penetration times the
        # restoring force. Position mode retains the coordinate-work sign.
        return abs(distance)

    def energy_force(self,distance,*,radius=None):
        _number(distance,'signed distance to outside wall')
        gap = -float(distance)
        if gap <= 0. or self.epsilon == 0. or (self.cutoff is not None and gap >= self.cutoff):
            return 0.,0.
        energy,force = self.epsilon*gap*gap,2.*self.epsilon*gap
        if not isfinite(energy) or not isfinite(force):
            raise ValueError('outside wall energy or force exceeds the finite range')
        return energy,force

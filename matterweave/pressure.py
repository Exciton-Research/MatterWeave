"""Whole-cell mechanical pressure in reduced units."""

from math import isfinite, prod
from typing import NamedTuple


_COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


class PressureTensor(NamedTuple):
    xx: float
    yy: float
    zz: float
    xy: float
    xz: float
    yz: float

    @property
    def scalar(self):
        """Hydrostatic pressure, positive in compression."""
        return self.xx/3 + self.yy/3 + self.zz/3

    @property
    def stress(self):
        """Cauchy stress components in the same order, positive in tension."""
        return tuple(-p for p in self)


def _add_outer(tally, displacement, force):
    for k, (a, b) in enumerate(_COMPONENTS):
        tally[k] += displacement[a] * force[b]


def _from_moments(moments, lengths):
    volume = prod(map(float, lengths))
    if volume <= 0 or not isfinite(volume):
        raise ValueError("pressure requires a finite positive cell volume")
    tensor = PressureTensor(*(float(value)/volume for value in moments))
    if not all(map(isfinite, tensor)):
        raise ValueError("pressure exceeds finite range")
    return tensor


def pressure_tensor(state, evaluation):
    """Combine a serial virial evaluation with the velocities of the same snapshot."""
    if state.cell is None:
        raise ValueError("pressure requires a periodic cell")
    if evaluation.virial is None:
        raise ValueError("pressure requires an evaluation with virial=True")
    moments = list(evaluation.virial)
    for mass, v in zip(state.masses, state.velocities):
        _add_outer(moments, v, tuple(mass*x for x in v))
    return _from_moments(moments, state.cell.lengths)

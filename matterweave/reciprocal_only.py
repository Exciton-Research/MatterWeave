"""Reciprocal electrostatic sums without real-space or molecular pair terms."""

from dataclasses import dataclass

from .electrostatics import Ewald
from .mesh import PPPM


def _settings(model):
    if model.special_bonds is not None:raise ValueError('reciprocal-only electrostatics do not apply molecular pair corrections')


def _no_real(state):
    if getattr(state,'_image_special',None) is not None:raise ValueError('reciprocal-only electrostatics do not apply image pair corrections')
    return 0.


@dataclass(frozen=True)
class ReciprocalEwald(Ewald):
    """Fourier Ewald, self, background and optional slab terms; no real pairs."""
    def __post_init__(self):super().__post_init__();_settings(self)

    def _real(self,state,forces,tally):return _no_real(state)


@dataclass(frozen=True)
class ReciprocalPPPM(PPPM):
    """FFT mesh, self, background and optional slab terms; no real pairs."""
    def __post_init__(self):super().__post_init__();_settings(self)

    def _real(self,state,forces,tally):return _no_real(state)

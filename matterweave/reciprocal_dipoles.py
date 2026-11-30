"""Reciprocal charge/dipole contributions with body torques and no real pairs."""

from dataclasses import dataclass

from .dipole_ewald import DipoleEwald
from .dipole_mesh import DipolePPPM
from .reciprocal_only import _settings,_no_real


@dataclass(frozen=True)
class ReciprocalDipoleEwald(DipoleEwald):
    """Fourier charge/dipole, self, background and slab terms without real pairs."""
    def __post_init__(self):super().__post_init__();_settings(self)

    def _real(self,state,moments,accumulate):return _no_real(state)


@dataclass(frozen=True)
class ReciprocalDipolePPPM(DipolePPPM):
    """FFT charge/dipole, self, background and slab terms without real pairs."""
    def __post_init__(self):super().__post_init__();_settings(self)

    def _real(self,state,moments,accumulate):return _no_real(state)

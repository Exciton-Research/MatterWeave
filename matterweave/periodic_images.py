"""Lattice-image sums for pair, embedding and split electrostatic models."""

from dataclasses import dataclass,field

from .potentials import _VirialPotential,LennardJones,LennardJonesMixture,TabulatedPair
from .interactions import Morse,Buckingham,Yukawa,SoftPair
from .class2 import Class2LennardJones
from .electrostatics import Coulomb,Ewald
from .mesh import PPPM
from .dipoles import DipoleCut
from .dipole_shifted import DipoleShiftedForce
from .dipole_ewald import DipoleEwald
from .dipole_mesh import DipolePPPM
from .special_bonds import ImageSpecialBonds
from .gayberne import GayBerne
from .charmm import CharmmLennardJones
from .resquared import RESquared
from .colloid import Colloid
from .yukawa_colloid import YukawaColloid
from .radial_mixture import BornMayerHuggins,RadialMixture
from .eam import EAM
from .adp import ADP


IMAGE_PAIR_TYPES = (LennardJones,LennardJonesMixture,TabulatedPair,Morse,Buckingham,Yukawa,
                    SoftPair,Class2LennardJones,CharmmLennardJones,GayBerne,RESquared,Coulomb,Ewald,PPPM,
                    DipoleCut,DipoleShiftedForce,DipoleEwald,DipolePPPM,Colloid,YukawaColloid,
                    BornMayerHuggins,RadialMixture,EAM,ADP)
EXCLUSION_TYPES = (Ewald,PPPM,DipoleEwald,DipolePPPM)


class _ImageState:
    # A local read-only view selects image enumeration for this one model.
    # Original state, other potentials and reusable neighbor caches are untouched.
    _sum_periodic_images = True

    def __init__(self,state,limit,special=None):
        self._original = state
        self._image_limit = limit
        self._image_special = special

    def __getattr__(self,name):
        return getattr(self._original,name)


@dataclass(frozen=True)
class PeriodicImages(_VirialPotential):
    """Sum every image inside a supported model's finite or real-space cutoff.

    Self images add energy, cell virial and possible dipole torque,
    with zero center force. Long-range reciprocal/self/background terms
    remain primary-cell contributions.
    EAM and ADP include image densities and angular moments, with embedding
    and angular energies evaluated once per primary particle.
    Split long-range models retain their single nearest-image bare
    exclusion. ImageSpecialBonds supplies explicitly translated topology for
    finite pairs and bare long-range corrections, including self images.
    """

    pair: object = field(default_factory=LennardJones)
    max_images: int = 100000
    image_special_bonds: object = None

    def __post_init__(self):
        if type(self.pair) not in IMAGE_PAIR_TYPES:
            raise ValueError('periodic images require a supported pair, EAM, ADP or electrostatic model')
        if getattr(self.pair,'slab_factor',None) is not None:
            raise ValueError('slab electrostatics do not support PeriodicImages')
        if getattr(self.pair,'special_bonds',None) is not None and type(self.pair) not in EXCLUSION_TYPES:
            raise ValueError('finite periodic image pairs require image-resolved molecular exclusions; special_bonds is not supported')
        if type(self.max_images) is not int or self.max_images <= 0:
            raise ValueError('max_images must be a positive integer')
        if self.image_special_bonds is not None:
            if type(self.pair) in (EAM,ADP):
                raise ValueError('EAM and ADP image sums do not support molecular exclusions')
            if not isinstance(self.image_special_bonds,ImageSpecialBonds):
                raise ValueError('image_special_bonds requires an ImageSpecialBonds topology')
            if getattr(self.pair,'special_bonds',None) is not None:
                raise ValueError('choose ordinary or image-resolved molecular exclusions')

    @property
    def uses_charges(self):
        return bool(getattr(self.pair,'uses_charges',False))

    def _evaluate(self,state,tally):
        if self.image_special_bonds is not None:
            self.image_special_bonds._validate_state(state)
        return self.pair._evaluate(_ImageState(state,self.max_images,self.image_special_bonds),tally)

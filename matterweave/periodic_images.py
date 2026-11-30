"""Lattice-image sums for pair, embedding and split electrostatic models."""

from dataclasses import dataclass,field

from .ewald_real import EwaldReal,DipoleEwaldReal

from .potentials import _VirialPotential,LennardJones,LennardJonesMixture,TabulatedPair
from .mofff import DampedBuckingham,MOFFFPairs
from .yaff_pairs import YAFFPairs
from .special_radial import Beck,Pirani,WangFrenkel
from .nm_pairs import NMPair,SplitNMPair
from .dielectric_correction import DielectricCorrection
from .fluid_radial import BornGaussian,Pedone,UhlenbeckFord,HarmonicRepulsion
from .momb import MOMB
from .softcore_lj import SoftCoreLennardJones
from .softcore_coulomb import SoftCoreCoulomb
from .gapsys_coulomb import GapsysCoulomb
from .softcore_morse import SoftCoreMorse
from .softcore_charmm import SoftCoreCharmmLennardJones
from .softcore_ewald_real import SoftCoreEwaldReal
from .gapsys_lj import GapsysLennardJones,GapsysClass2LennardJones
from .softcore_class2 import SoftCoreClass2LennardJones
from .slater_coulomb import SlaterCoulomb
from .gromacs import GromacsLennardJones,GromacsCoulomb
from .coulomb_exclusions import CoulombExclusions
from .e3b import E3B
from .vashishta import Vashishta
from .edip import EDIP
from .eim import EIM
from .snap import SNAP
from .bond_valence import BondValence,BondValenceVector
from .relres import RelResLennardJones,RelResPairs
from .slater_ewald import SlaterEwald
from .mdf_pairs import MDFPairs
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
from .charmm_force_switch import CharmmForceSwitch,CoulombShiftedForce
from .resquared import RESquared
from .colloid import Colloid
from .yukawa_colloid import YukawaColloid
from .radial_mixture import BornMayerHuggins,RadialMixture
from .mie import Mie,MieMixture
from .zbl import ZBL,ZBLMixture
from .gaussian_pairs import GaussianPair,GaussianBarrier,GaussianMixture
from .expanded_lj import ExpandedLennardJones,ExpandedLennardJonesMixture
from .cubic_lj import CubicLennardJones,CubicLennardJonesMixture
from .cosine_pair import CosineSquaredPair,CosineSquaredMixture
from .smooth_lj import SmoothLennardJones,SmoothLennardJonesMixture
from .spica import SPICAPairs
from .charmm_coulomb import CharmmCoulomb
from .sphere_expanded_lj import SphereExpandedLennardJones,SphereExpandedLennardJonesMixture
from .sphere_lj import SphereLennardJones,SphereLennardJonesMixture
from .pair_expression import ExpressionPair,ChargeExpressionPair,SphereExpressionPair
from .eam import EAM
from .adp import ADP
from .neural_network import NeuralNetworkPotential


IMAGE_PAIR_TYPES = (SoftCoreCharmmLennardJones,SoftCoreEwaldReal,SoftCoreMorse,GapsysLennardJones,GapsysClass2LennardJones,GapsysCoulomb,SoftCoreClass2LennardJones,SoftCoreCoulomb,SoftCoreLennardJones,EwaldReal,DipoleEwaldReal,SNAP,NMPair,SplitNMPair,EIM,EDIP,Vashishta,BondValence,BondValenceVector,E3B,CoulombExclusions,GromacsLennardJones,GromacsCoulomb,RelResLennardJones,RelResPairs,SlaterEwald,SlaterCoulomb,MOMB,MDFPairs,BornGaussian,Pedone,UhlenbeckFord,HarmonicRepulsion,DielectricCorrection,Beck,Pirani,WangFrenkel,YAFFPairs,DampedBuckingham,MOFFFPairs,LennardJones,LennardJonesMixture,TabulatedPair,Morse,Buckingham,Yukawa,
                    SoftPair,Class2LennardJones,CharmmLennardJones,GayBerne,RESquared,Coulomb,Ewald,PPPM,
                    DipoleCut,DipoleShiftedForce,DipoleEwald,DipolePPPM,Colloid,YukawaColloid,
                    BornMayerHuggins,RadialMixture,EAM,ADP,NeuralNetworkPotential,CharmmForceSwitch,CoulombShiftedForce,Mie,MieMixture,
                    ExpressionPair,ChargeExpressionPair,SphereExpressionPair,ZBL,ZBLMixture,GaussianPair,GaussianBarrier,GaussianMixture,
                    ExpandedLennardJones,ExpandedLennardJonesMixture,SphereExpandedLennardJones,SphereExpandedLennardJonesMixture,SphereLennardJones,SphereLennardJonesMixture,
                    CubicLennardJones,CubicLennardJonesMixture,CosineSquaredPair,CosineSquaredMixture,
                    SmoothLennardJones,SmoothLennardJonesMixture,SPICAPairs,CharmmCoulomb)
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
    Neural descriptors retain distinct neighbor-image entries; atomic
    networks are evaluated once per primary particle.
    Split long-range models retain their single nearest-image bare
    exclusion. ImageSpecialBonds supplies explicitly translated topology for
    finite pairs and bare long-range corrections, including self images.
    """

    pair: object = field(default_factory=LennardJones)
    max_images: int = 100000
    image_special_bonds: object = None

    def __post_init__(self):
        if type(self.pair) not in IMAGE_PAIR_TYPES:
            raise ValueError('periodic images require a supported pair, metal, neural or electrostatic model')
        if getattr(self.pair,'slab_factor',None) is not None:
            raise ValueError('slab electrostatics do not support PeriodicImages')
        if getattr(self.pair,'special_bonds',None) is not None and type(self.pair) not in EXCLUSION_TYPES:
            raise ValueError('finite periodic image pairs require image-resolved molecular exclusions; special_bonds is not supported')
        if type(self.max_images) is not int or self.max_images <= 0:
            raise ValueError('max_images must be a positive integer')
        if self.image_special_bonds is not None:
            if type(self.pair) is SNAP:raise ValueError('SNAP environments do not use molecular exclusion weights')
            if type(self.pair) is EIM:
                raise ValueError('EIM ionic environments do not use molecular exclusion weights')
            if type(self.pair) is EDIP:
                raise ValueError('EDIP environments do not use molecular exclusion weights')
            if type(self.pair) is Vashishta:
                raise ValueError('Vashishta corrections do not use molecular exclusion weights')
            if type(self.pair) is E3B:
                raise ValueError('E3B water corrections do not use molecular exclusion weights')
            if type(self.pair) in (BondValence,BondValenceVector):
                raise ValueError('bond-valence corrections do not use molecular exclusion weights')
            if type(self.pair) in (EAM,ADP,NeuralNetworkPotential):
                raise ValueError('metal and neural image sums do not support molecular exclusions')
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

    def symmetry_values(self,state):
        """Return primary-site descriptor rows for a wrapped neural model."""
        if type(self.pair) is not NeuralNetworkPotential:
            raise ValueError('symmetry values require a wrapped neural model')
        return self.pair.symmetry_values(_ImageState(state,self.max_images))

    def atomic_energies(self,state):
        """Return primary-site atomic energies for a wrapped neural model."""
        if type(self.pair) is not NeuralNetworkPotential:
            raise ValueError('atomic energies require a wrapped neural model')
        return self.pair.atomic_energies(_ImageState(state,self.max_images))

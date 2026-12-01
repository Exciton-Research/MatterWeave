"""Explicit native interaction registry and safe JSON specifications.

No source code or import path from an input file is executed. Only classes
listed here may be reconstructed from a run file or checkpoint.
"""

from .ewald_real import EwaldReal,DipoleEwaldReal

from .reciprocal_dipoles import ReciprocalDipoleEwald,ReciprocalDipolePPPM

from .reciprocal_only import ReciprocalEwald,ReciprocalPPPM

from .softcore_lj import SoftCoreLennardJones
from .softcore_numpy import NumpySoftCoreLennardJones
from .softcore_coulomb import SoftCoreCoulomb
from .gapsys_coulomb import GapsysCoulomb
from .softcore_morse import SoftCoreMorse
from .softcore_charmm import SoftCoreCharmmLennardJones
from .softcore_ewald_real import SoftCoreEwaldReal
from .gapsys_lj import GapsysLennardJones,GapsysClass2LennardJones
from .softcore_class2 import SoftCoreClass2LennardJones

from .zero_pair import ZeroPair

from .zero_bonded import ZeroBonds,ZeroAngles,ZeroDihedrals,ZeroImpropers

from dataclasses import fields, replace
from pathlib import Path

from .electrostatics import Coulomb, Ewald
from .mesh import PPPM
from .qeq import ChargeEquilibration
from .acks2 import ACKS2
from .overlap_qeq import QTPIE,RelativeQEq
from .streitz import StreitzMintmire,SlaterQEq
from .ctip import CTIP
from .resquared import RESquared
from .neural_network import NeuralNetworkPotential
from .walls import PlanarWall
from .wall_table import TabulatedWall
from .wall_expression import ExpressionWall
from .wall_outside import OutsideHarmonicWall
from .wall_region import RegionWall
from .regions import region_spec
from .reflection import ReflectingWalls
from .thermal_walls import ThermalWalls
from .charmm import CharmmDihedrals,CharmmLennardJones,TypedImpropers,UreyBradleyAngles
from .eam import EAM
from .adp import ADP
from .meam_spline import SplineMEAM
from .meam import MEAM
from .meam_multistate import MSMEAM
from .rebo import REBO
from .airebo import AIREBO,AIREBOMorse,AIREBOBC
from .reaxff import ReaxFF
from .granular import GranularContact, GranularPlane
from .granular_sds import GranularSDS,GranularSDSPlane
from .mdr import MDRContact
from .cmap import CMAP
from .class2_extended import Class2P6Angles,Class2XEAngles,Class2XEDihedrals
from .charmm_force_switch import CharmmForceSwitch,CharmmForceSwitchDihedrals,CoulombShiftedForce
from .charge_sites import ElectricField,TIP4PCharges
from .activation_schedule import ActivationSchedule
from .dihedral_models import (_ProperDihedrals,MultiHarmonicDihedrals,NHarmonicDihedrals,
    QuadraticDihedrals,HelixDihedrals,CosineSquaredRestrictedDihedrals,CosineShiftExpDihedrals)
from .angle_extensions import CosinePeriodicAngles,CosineShiftAngles,CosineShiftExpAngles,CosineSquaredRestrictedAngles
from .bond_extensions import GeneralizedFENEBonds,NonlinearBonds,ShiftedHarmonicBonds,CutShiftedHarmonicBonds,GaussianBonds
from .bonded_expressions import _BondedExpression,ExpressionBonds,ExpressionAngles,ExpressionDihedrals
from .pair_expression import ExpressionPair,ChargeExpressionPair,SphereExpressionPair
from .granular_material import MaterialContact,MaterialPlane
from .granular_jkr import JKRContact,JKRPlane
from .granular_plastic import LinearPlasticContact,LinearPlasticPlane,NonlinearPlasticContact,NonlinearPlasticPlane
from .periodic_images import PeriodicImages
from .longrange_qeq import LongRangeQEq
from .fields import UniformField
from .class2 import Class2Bonds,Class2Angles,Class2Dihedrals,Class2Impropers,Class2LennardJones
from .gayberne import GayBerne
from .dipoles import DipoleCut,DipoleField
from .dipole_ewald import DipoleEwald
from .dipole_mesh import DipolePPPM
from .dipole_shifted import DipoleShiftedForce
from .covalent import (StillingerWeber, Tersoff, StillingerWeberMixture, TersoffMixture,
                       TersoffZBL, TersoffZBLMixture)
from .tersoff_modified import TersoffModified,TersoffModifiedMixture
from .shifted_tersoff import ShiftedTersoff
from .induced_dipoles import InducedDipoles
from .polarizable_qeq import PolarizableQEq
from .drude import TholeCorrection
from .interactions import (Buckingham, CosineAngles, FENEBonds, HarmonicImpropers, Morse,
                           MorseBonds, OPLSDihedrals, SoftPair, TypedAngles, TypedBonds, TypedDihedrals, Yukawa)
from .angle_models import CosineSquaredAngles,CosineDeltaAngles,FourierAngles
from .expanded_fene import ExpandedFENEBonds
from .colloid import Colloid
from .yukawa_colloid import YukawaColloid
from .radial_mixture import BornMayerHuggins,RadialMixture
from .mie import Mie,MieMixture
from .zbl import ZBL,ZBLMixture
from .gaussian_pairs import GaussianPair,GaussianBarrier,GaussianMixture
from .expanded_lj import ExpandedLennardJones,ExpandedLennardJonesMixture
from .sphere_expanded_lj import SphereExpandedLennardJones,SphereExpandedLennardJonesMixture
from .sphere_lj import SphereLennardJones,SphereLennardJonesMixture
from .comb import COMB
from .comb3 import COMB3
from .reactive_polarization import ReactivePolarization
from .charge_dynamics import ChargeDynamics
from .charge_schedule import ScheduledCharges
from .improper_models import CVFFImpropers,UmbrellaImpropers,FourierImpropers
from .distance_impropers import DistanceImpropers,SquaredDistanceImpropers
from .covalent_images import CovalentImages
from .rebo_images import REBOImages
from .airebo_images import AIREBOImages
from .meam_images import MEAMImages
from .cubic_lj import CubicLennardJones,CubicLennardJonesMixture
from .cosine_pair import CosineSquaredPair,CosineSquaredMixture
from .smooth_lj import SmoothLennardJones,SmoothLennardJonesMixture
from .gaussian_angles import GaussianAngles
from .meltable_angles import MeltableWormlikeAngles
from .bending_polynomials import QuarticAngles,MM3Angles,SimpleFourierAngles
from .cross_angles import CrossAngles
from .spica import SPICAAngles,SPICAPairs
from .bonded_tables import TabulatedBonds,TabulatedAngles
from .dipole_angles import DipoleAngles
from .polynomial_bonds import GromosBonds,QuarticExponentialBonds
from .cosine_impropers import CosineSquaredImpropers,RingImpropers
from .initial_bonds import InitialLengthBonds
from .chunk_springs import ChunkSprings
from .gyration_spring import GyrationSpring
from .density_bias import DensityModeBias
from .group_torque_drive import GroupTorqueDrive
from .flow_momentum import FlowMomentumConstraint
from .one_way import OneWayGate
from .momentum_control import MomentumControl
from .recenter import Recenter
from .self_propulsion import SelfPropulsion
from .self_alignment import SelfAlignment
from .temperature_rescale import TemperatureRescale
from .heat_drive import HeatDrive
from .berendsen import BerendsenTemperature
from .berendsen_pressure import BerendsenPressure
from .cell_deformation import CellDeformation
from .cell_oscillation import CellOscillation
from .cell_polynomial import CellPolynomial
from .cell_schedule import CellSchedule
from .cell_flow import CellFlow
from .flow_temperature_control import FlowTemperatureControl
from .canonical_rescale import CanonicalVelocityRescale
from .csld import CSLDTemperature
from .particle_springs import ParticleSprings
from .group_spring import GroupSpring
from .group_pull import GroupPull
from .attraction_field import AttractionField
from .cosine_acceleration import CosineAcceleration
from .intrinsic_torque import IntrinsicTorque
from .sphere_rotational_drag import SphereRotationalDrag
from .viscous_drag import ViscousDrag
from .nonlinear_sphere_drag import NonlinearSphereDrag
from .cundall_damping import CundallDamping
from .torque_override import TorqueOverride
from .force_override import ForceOverride
from .average_force import AverageForce
from .force_projection import ForceProjection
from .spherical_dihedrals import SphericalDihedrals
from .dihedral_tables import TabulatedDihedrals
from .bend_weighted_dihedrals import BendWeightedDihedrals
from .uf3 import UF3
from .mofff import DampedBuckingham,MOFFFPairs,CosineBuckinghamAngles
from .mm3_bonds import MM3Bonds
from .yaff_pairs import YAFFPairs
from .special_radial import Beck,Pirani,WangFrenkel
from .nm_pairs import NMPair,SplitNMPair
from .dielectric_correction import DielectricCorrection
from .fluid_radial import BornGaussian,Pedone,UhlenbeckFord,HarmonicRepulsion
from .momb import MOMB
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
from .interactions import _Typed
from .dreiding_hbond import DreidingHydrogenBonds
from .charmm_coulomb import CharmmCoulomb,CharmmImplicitDihedrals
from .potentials import (FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones,
                         LennardJonesMixture, TabulatedPair)
from .special_bonds import SpecialBonds,DrudeSpecialBonds,ImageSpecialBonds


STYLES = {
    'ewald_real':EwaldReal,'dipole_ewald_real':DipoleEwaldReal,
    'reciprocal_dipole_ewald':ReciprocalDipoleEwald,'reciprocal_dipole_pppm':ReciprocalDipolePPPM,
    'reciprocal_ewald':ReciprocalEwald,'reciprocal_pppm':ReciprocalPPPM,
    'zero_pair':ZeroPair,
    'zero_bonds':ZeroBonds,'zero_angles':ZeroAngles,'zero_dihedrals':ZeroDihedrals,'zero_impropers':ZeroImpropers,'snap': SNAP,
    'reaxff': ReaxFF,
    'rebo': REBO,'airebo': AIREBO,'airebo_morse': AIREBOMorse,'airebo_bc': AIREBOBC,
    'dipole_cut': DipoleCut,'dipole_field': DipoleField,
    'dipole_ewald': DipoleEwald,
    'dipole_pppm': DipolePPPM,
    'dipole_sf': DipoleShiftedForce,
    'gayberne': GayBerne,
    'class2_lj': Class2LennardJones,
    'class2_bonds': Class2Bonds,'class2_angles': Class2Angles,
    'class2_dihedrals': Class2Dihedrals,'class2_impropers': Class2Impropers,
    'granular': GranularContact,
    'granular_sds': GranularSDS, 'granular_sds_plane': GranularSDSPlane,
    'mdr': MDRContact,
    'cmap': CMAP,
    'class2_p6_angles': Class2P6Angles, 'class2xe_angles': Class2XEAngles,
    'class2xe_dihedrals': Class2XEDihedrals,
    'charmm_force_switch': CharmmForceSwitch, 'charmm_force_switch_dihedrals': CharmmForceSwitchDihedrals,
    'coulomb_shifted_force': CoulombShiftedForce,
    'electric_field': ElectricField, 'tip4p_charges': TIP4PCharges,
    'multi_harmonic_dihedrals': MultiHarmonicDihedrals, 'nharmonic_dihedrals': NHarmonicDihedrals,
    'quadratic_dihedrals': QuadraticDihedrals, 'helix_dihedrals': HelixDihedrals,
    'cosine_squared_restricted_dihedrals': CosineSquaredRestrictedDihedrals,
    'cosine_shift_exp_dihedrals': CosineShiftExpDihedrals,
    'cosine_periodic_angles': CosinePeriodicAngles, 'cosine_shift_angles': CosineShiftAngles,
    'cosine_shift_exp_angles': CosineShiftExpAngles, 'cosine_squared_restricted_angles': CosineSquaredRestrictedAngles,
    'fene_nm_bonds': GeneralizedFENEBonds, 'nonlinear_bonds': NonlinearBonds,
    'shifted_harmonic_bonds': ShiftedHarmonicBonds, 'cut_shifted_harmonic_bonds': CutShiftedHarmonicBonds,
    'gaussian_bonds': GaussianBonds,
    'expression_bonds': ExpressionBonds, 'expression_angles': ExpressionAngles, 'expression_dihedrals': ExpressionDihedrals,
    'expression_pair': ExpressionPair,
    'charge_expression_pair': ChargeExpressionPair, 'sphere_expression_pair': SphereExpressionPair,
    'material_contact': MaterialContact, 'material_plane': MaterialPlane,
    'jkr_contact': JKRContact, 'jkr_plane': JKRPlane,
    'linear_plastic': LinearPlasticContact, 'linear_plastic_plane': LinearPlasticPlane,
    'nonlinear_plastic': NonlinearPlasticContact, 'nonlinear_plastic_plane': NonlinearPlasticPlane,
    'periodic_images': PeriodicImages,
    'granular_plane': GranularPlane, 'uniform_field': UniformField,
    'qeq': ChargeEquilibration,
    'qeq_long_range': LongRangeQEq,
    'acks2': ACKS2,
    'qtpie': QTPIE,
    'qeq_relative': RelativeQEq,
    'streitz': StreitzMintmire,
    'slater_qeq': SlaterQEq,
    'ctip': CTIP,
    'resquared': RESquared,
    'neural_network': NeuralNetworkPotential,
    'planar_wall': PlanarWall,
    'tabulated_wall': TabulatedWall,
    'expression_wall': ExpressionWall,
    'outside_harmonic_wall': OutsideHarmonicWall,
    'region_wall': RegionWall,
    'reflecting_walls': ReflectingWalls,
    'thermal_walls': ThermalWalls,
    'lennard_jones': LennardJones, 'lennard_jones_mixture': LennardJonesMixture,
    'tabulated_pair': TabulatedPair, 'bonds': HarmonicBonds, 'angles': HarmonicAngles,
    'dihedrals': FourierDihedrals, 'morse': Morse, 'buckingham': Buckingham,
    'yukawa': Yukawa, 'soft': SoftPair, 'fene_bonds': FENEBonds,
    'typed_bonds': TypedBonds, 'typed_angles': TypedAngles, 'typed_dihedrals': TypedDihedrals,
    'coulomb': Coulomb, 'ewald': Ewald, 'pppm': PPPM,
    'charmm_lj': CharmmLennardJones, 'charmm_dihedrals': CharmmDihedrals,
    'urey_bradley_angles': UreyBradleyAngles, 'typed_impropers': TypedImpropers,
    'morse_bonds': MorseBonds, 'cosine_angles': CosineAngles,
    'cosine_squared_angles': CosineSquaredAngles, 'cosine_delta_angles': CosineDeltaAngles,
    'fourier_angles': FourierAngles,
    'expanded_fene_bonds': ExpandedFENEBonds,
    'colloid': Colloid,
    'yukawa_colloid': YukawaColloid,
    'born': BornMayerHuggins, 'radial_mixture': RadialMixture,
    'mie': Mie, 'mie_mixture': MieMixture,
    'zbl': ZBL, 'zbl_mixture': ZBLMixture,
    'gaussian_pair': GaussianPair, 'gaussian_barrier': GaussianBarrier, 'gaussian_mixture': GaussianMixture,
    'expanded_lj': ExpandedLennardJones, 'expanded_lj_mixture': ExpandedLennardJonesMixture,
    'sphere_expanded_lj': SphereExpandedLennardJones, 'sphere_expanded_lj_mixture': SphereExpandedLennardJonesMixture,
    'sphere_lj': SphereLennardJones,'sphere_lj_mixture': SphereLennardJonesMixture,
    'comb': COMB,
    'comb3': COMB3,
    'reactive_polarization': ReactivePolarization,
    'charge_dynamics': ChargeDynamics,
    'scheduled_charges': ScheduledCharges,
    'cvff_impropers': CVFFImpropers, 'umbrella_impropers': UmbrellaImpropers,
    'fourier_impropers': FourierImpropers,
    'distance_impropers': DistanceImpropers, 'squared_distance_impropers': SquaredDistanceImpropers,
    'covalent_images': CovalentImages,
    'rebo_images': REBOImages,
    'airebo_images': AIREBOImages,
    'meam_images': MEAMImages,
    'cubic_lj': CubicLennardJones,'cubic_lj_mixture': CubicLennardJonesMixture,
    'cosine_squared_pair': CosineSquaredPair,'cosine_squared_mixture': CosineSquaredMixture,
    'smooth_lj': SmoothLennardJones,'smooth_lj_mixture': SmoothLennardJonesMixture,
    'gaussian_angles': GaussianAngles,
    'meltable_wormlike_angles': MeltableWormlikeAngles,
    'quartic_angles': QuarticAngles,'mm3_angles': MM3Angles,'simple_fourier_angles': SimpleFourierAngles,
    'cross_angles': CrossAngles,
    'spica_angles': SPICAAngles,'spica_pairs': SPICAPairs,
    'tabulated_bonds': TabulatedBonds,'tabulated_angles': TabulatedAngles,
    'dipole_angles': DipoleAngles,
    'gromos_bonds': GromosBonds,'quartic_exp_bonds': QuarticExponentialBonds,
    'cosine_squared_impropers': CosineSquaredImpropers,'ring_impropers': RingImpropers,
    'initial_length_bonds': InitialLengthBonds,
    'chunk_springs': ChunkSprings,
    'gyration_spring': GyrationSpring,
    'density_mode_bias': DensityModeBias,
    'group_torque_drive': GroupTorqueDrive,
    'flow_momentum_constraint': FlowMomentumConstraint,
    'one_way_gate': OneWayGate,
    'momentum_control': MomentumControl,
    'recenter': Recenter,
    'self_propulsion': SelfPropulsion,
    'self_alignment': SelfAlignment,
    'temperature_rescale': TemperatureRescale,
    'heat_drive': HeatDrive,
    'berendsen_temperature': BerendsenTemperature,
    'berendsen_pressure': BerendsenPressure,
    'cell_deformation': CellDeformation,
    'cell_oscillation': CellOscillation,
    'cell_polynomial': CellPolynomial,
    'cell_schedule': CellSchedule,
    'cell_flow': CellFlow,
    'flow_temperature_control': FlowTemperatureControl,
    'canonical_velocity_rescale': CanonicalVelocityRescale,
    'csld_temperature': CSLDTemperature,
    'particle_springs': ParticleSprings,
    'group_spring': GroupSpring,
    'group_pull': GroupPull,
    'activation_schedule': ActivationSchedule,
    'softcore_lj': SoftCoreLennardJones,
    'softcore_lj_numpy': NumpySoftCoreLennardJones,
    'softcore_coulomb': SoftCoreCoulomb,
    'softcore_class2': SoftCoreClass2LennardJones,
    'gapsys_coulomb': GapsysCoulomb,
    'softcore_charmm_lj': SoftCoreCharmmLennardJones,
    'softcore_ewald_real': SoftCoreEwaldReal,
    'softcore_morse': SoftCoreMorse,
    'gapsys_lj': GapsysLennardJones,
    'gapsys_class2': GapsysClass2LennardJones,
    'attraction_field': AttractionField,
    'cosine_acceleration': CosineAcceleration,
    'intrinsic_torque': IntrinsicTorque,
    'sphere_rotational_drag': SphereRotationalDrag,
    'viscous_drag': ViscousDrag,
    'nonlinear_sphere_drag': NonlinearSphereDrag,
    'cundall_damping': CundallDamping,
    'torque_override': TorqueOverride,
    'force_override': ForceOverride,
    'average_force': AverageForce,
    'force_projection': ForceProjection,
    'spherical_dihedrals': SphericalDihedrals,
    'tabulated_dihedrals': TabulatedDihedrals,
    'bend_weighted_dihedrals': BendWeightedDihedrals,
    'uf3': UF3,
    'mm3_bonds': MM3Bonds,
    'yaff_pairs': YAFFPairs,
    'nm': NMPair,'nm_split': SplitNMPair,'beck': Beck,'pirani': Pirani,'wang_frenkel': WangFrenkel,
    'dielectric_correction': DielectricCorrection,
    'coulomb_exclusions': CoulombExclusions,
    'e3b': E3B,
    'vashishta': Vashishta,
    'edip': EDIP,
    'eim': EIM,
    'bond_valence': BondValence,'bond_valence_vector': BondValenceVector,
    'gromacs_lj': GromacsLennardJones,'gromacs_coulomb': GromacsCoulomb,
    'relres_lj': RelResLennardJones,'relres_pairs': RelResPairs,
    'slater_ewald': SlaterEwald,
    'slater_coulomb': SlaterCoulomb,
    'momb': MOMB,
    'mdf_pairs': MDFPairs,
    'born_gaussian': BornGaussian,'pedone': Pedone,'uhlenbeck_ford': UhlenbeckFord,'harmonic_repulsion': HarmonicRepulsion,
    'damped_buckingham': DampedBuckingham,
    'mofff_pairs': MOFFFPairs,
    'cosine_buckingham_angles': CosineBuckinghamAngles,
    'dreiding_hydrogen_bonds': DreidingHydrogenBonds,
    'charmm_coulomb': CharmmCoulomb,'charmm_implicit_dihedrals': CharmmImplicitDihedrals,
    'opls_dihedrals': OPLSDihedrals, 'harmonic_impropers': HarmonicImpropers,
    'eam': EAM, 'adp': ADP, 'meam_spline': SplineMEAM, 'meam': MEAM, 'meam_ms': MSMEAM,
    'stillinger_weber': StillingerWeber, 'tersoff': Tersoff,
    'stillinger_weber_mixture': StillingerWeberMixture, 'tersoff_mixture': TersoffMixture,
    'tersoff_zbl': TersoffZBL, 'tersoff_zbl_mixture': TersoffZBLMixture,
    'tersoff_modified': TersoffModified, 'tersoff_modified_mixture': TersoffModifiedMixture,
    'shifted_tersoff': ShiftedTersoff,
    'induced_dipoles': InducedDipoles,
    'qeq_polarizable': PolarizableQEq,
    'thole': TholeCorrection,
}


def potential_spec(potential):
    styles = {cls: name for name, cls in STYLES.items()}
    if type(potential) not in styles:
        raise ValueError('native interactions must use a registered potential class')
    result = dict(style=styles[type(potential)])
    for f in fields(potential):
        if not f.init:
            continue
        value = getattr(potential, f.name)
        if type(potential) is FlowTemperatureControl and f.name in ('control','flow'):value=potential_spec(value)
        if type(potential) is ChunkSprings and f.name=='reference':value=value.to_dict()
        if type(potential) is MDRContact and f.name=='region_walls':
            value=tuple((region_spec(region),gamma) for region,gamma in value)
        if type(potential) is OneWayGate and f.name=='region':value=region_spec(value)
        if type(potential) is RadialMixture and f.name == 'pairs':
            value = tuple((a,b,potential_spec(pair)) for a,b,pair in value)
        if type(potential) in (ActivationSchedule,ChargeDynamics,ScheduledCharges,CovalentImages,REBOImages,AIREBOImages,MEAMImages) and f.name=='model':value=potential_spec(value)
        if type(potential) in (PeriodicImages,ShiftedTersoff) and f.name == 'pair':
            value = potential_spec(value)
        if type(potential) in (LongRangeQEq,InducedDipoles,TIP4PCharges) and f.name == 'electrostatics':
            value = potential_spec(value)
        if ((type(potential) is PolarizableQEq and f.name == 'polarization') or
                (type(potential) is ReactivePolarization and f.name in ('reactive','polarization'))):
            value = potential_spec(value)
        if type(potential) in (IntrinsicTorque,TorqueOverride,ForceOverride,AverageForce,MomentumControl,TemperatureRescale,HeatDrive,BerendsenTemperature,CanonicalVelocityRescale,CSLDTemperature,Recenter,SelfPropulsion,SelfAlignment) and f.name=='region' and value is not None:value=region_spec(value)
        if type(potential) is RegionWall:
            if f.name == 'region':
                value = region_spec(value)
            elif f.name == 'wall':
                value = potential_spec(value)
        if isinstance(value, SpecialBonds):
            value = _special_spec(value)
        if isinstance(value,ImageSpecialBonds):
            value = dict(bonds=value.bonds,lj=value.lj,coul=value.coul)
        result[f.name] = value
    return result


def _special_spec(value):
    result = dict(bonds=value.bonds,lj=value.lj,coul=value.coul)
    if isinstance(value,DrudeSpecialBonds):
        result['pairs'] = value.pairs
    return result


def _special_from_spec(value):
    if not isinstance(value,dict):
        raise ValueError('interaction special_bonds must be an object')
    return (DrudeSpecialBonds if 'pairs' in value else SpecialBonds)(**value)


def potential_from_spec(spec, *, base_directory=None):
    if not isinstance(spec, dict) or not isinstance(spec.get('style'),str) or spec['style'] not in STYLES:
        raise ValueError('expected a registered native interaction style')
    params = dict(spec)
    style = params.pop('style')
    if style=='flow_temperature_control':
        params['control']=potential_from_spec(params.get('control'),base_directory=base_directory)
        params['flow']=potential_from_spec(params.get('flow'),base_directory=base_directory)
    if style=='snap' and 'file' in params:
        filename=params.pop('file');parameter_file=params.pop('parameter_file',None)
        if not isinstance(filename,str) or not filename or not isinstance(parameter_file,str) or not parameter_file:raise ValueError('SNAP requires local coefficient and parameter files')
        directory=Path(base_directory or Path.cwd())
        return SNAP.from_files(directory/filename,directory/parameter_file,**params)

    if style=='e3b' and 'preset' in params:
        return E3B.from_preset(**params)
    if style in ('tabulated_bonds','tabulated_angles','tabulated_dihedrals','bend_weighted_dihedrals') and 'files' in params:
        files=params.pop('files')
        if not isinstance(files,(tuple,list)):raise ValueError('bonded table files require rows of type, local path and section')
        resolved=[]
        for row in files:
            if not isinstance(row,(tuple,list)) or len(row)!=3 or not isinstance(row[1],str) or not row[1]:
                raise ValueError('bonded table files require type, local path and section')
            resolved.append((row[0],Path(base_directory or Path.cwd())/row[1],row[2]))
        return STYLES[style].from_files(resolved,**params)
    if style=='eam' and params.get('format')=='funcfl_alloy':
        params.pop('format');files=params.pop('files',None);mapping=params.pop('type_elements',())
        array_options = {name: params.pop(name) for name in ('array_backend', 'skin') if name in params}
        if params or not isinstance(files,(tuple,list)):
            raise ValueError('funcfl alloy requires files and optional type_elements')
        resolved=[]
        for row in files:
            if not isinstance(row,(tuple,list)) or len(row)!=2 or not isinstance(row[1],str) or not row[1]:
                raise ValueError('funcfl alloy files require element and local path rows')
            resolved.append((row[0],Path(base_directory or Path.cwd())/row[1]))
        return replace(EAM.from_funcfl_alloy(resolved,type_elements=mapping), **array_options)
    if style in ('activation_schedule','charge_dynamics','scheduled_charges','covalent_images','rebo_images','airebo_images','meam_images') and isinstance(params.get('model'),dict):
        params['model']=potential_from_spec(params['model'],base_directory=base_directory)
    if style == 'periodic_images' and params.get('image_special_bonds') is not None:
        if not isinstance(params['image_special_bonds'],dict):
            raise ValueError('image_special_bonds must be an object')
        params['image_special_bonds'] = ImageSpecialBonds(**params['image_special_bonds'])
    if style in ('periodic_images','shifted_tersoff') and isinstance(params.get('pair'),dict):
        params['pair'] = potential_from_spec(params['pair'],base_directory=base_directory)
    if style in ('qeq_long_range','induced_dipoles') and isinstance(params.get('electrostatics'),dict):
        params['electrostatics'] = potential_from_spec(params['electrostatics'],base_directory=base_directory)
    if style == 'qeq_polarizable' and isinstance(params.get('polarization'),dict):
        params['polarization'] = potential_from_spec(params['polarization'],base_directory=base_directory)
    if style=='tip4p_charges' and isinstance(params.get('electrostatics'),dict):
        params['electrostatics']=potential_from_spec(params['electrostatics'],base_directory=base_directory)
    if style == 'reactive_polarization':
        for name in ('reactive','polarization'):
            if isinstance(params.get(name),dict):
                params[name]=potential_from_spec(params[name],base_directory=base_directory)
    if style == 'region_wall' and isinstance(params.get('wall'),dict):
        if params['wall'].get('style') not in ('planar_wall','tabulated_wall','expression_wall'):
            raise ValueError('region radial law must be a planar, tabulated or expression wall')
        params['wall'] = potential_from_spec(params['wall'],base_directory=base_directory)
    if 'file' in params:
        filename = params.pop('file')
        if not isinstance(filename,str) or not filename:
            raise ValueError('potential file must be a nonempty local path')
        path = Path(base_directory or Path.cwd())/filename
        if style in ('tabulated_bonds','tabulated_angles','tabulated_dihedrals','bend_weighted_dihedrals'):
            return STYLES[style].from_file(path,**params)
        if style == 'uf3':
            return UF3.from_file(path,**params)
        if style == 'neural_network':
            format_ = params.pop('format','native')
            if format_ == 'n2p2':
                if params.keys()-{'type_elements','cflength','cfenergy'}:
                    raise ValueError('n2p2 files accept type_elements, cflength and cfenergy')
                return NeuralNetworkPotential.from_n2p2(path,**params)
            if format_ not in ('native','json'):
                raise ValueError('neural-network format must be native or n2p2')
            if params:
                raise ValueError('neural-network files contain all model parameters')
            return NeuralNetworkPotential.from_file(path)
        if style == 'tabulated_wall':
            return TabulatedWall.from_file(path,**params)
        if style == 'cmap':
            return CMAP.from_file(path,**params)
        if style in ('qeq','qeq_long_range','qeq_polarizable'):
            if params.get('special_bonds') is not None:
                params['special_bonds'] = _special_from_spec(params['special_bonds'])
            return STYLES[style].from_file(path,**params)
        if style == 'acks2':
            return ACKS2.from_file(path,**params)
        if style in ('streitz','slater_qeq','ctip'):
            return STYLES[style].from_file(path,**params)
        if style in ('qtpie','qeq_relative'):
            gaussian_file = params.pop('gaussian_file',None)
            if not isinstance(gaussian_file,str) or not gaussian_file:
                raise ValueError('overlap charge files require a Gaussian exponent file')
            return STYLES[style].from_files(path,Path(base_directory or Path.cwd())/gaussian_file,**params)
        mapping = params.pop('type_elements', ())
        if style=='vashishta':return Vashishta.from_file(path,type_elements=mapping,**params)
        if style=='edip':return EDIP.from_file(path,type_elements=mapping,**params)
        if style=='eim':return EIM.from_file(path,type_elements=mapping,**params)
        if style in ('comb','comb3'):
            if style=='comb3' and 'library_file' in params:
                library=params['library_file']
                if not isinstance(library,str) or not library:raise ValueError('COMB3 library_file requires a local path')
                params['library_file']=Path(base_directory or Path.cwd())/library
            return (COMB3 if style=='comb3' else COMB).from_file(path,type_elements=mapping,**params)
        if style == 'reaxff':
            gaussian_file = params.pop('gaussian_file',None)
            if gaussian_file is not None:
                if not isinstance(gaussian_file,str) or not gaussian_file:
                    raise ValueError('ReaxFF Gaussian exponent file must be a nonempty local path')
                gaussian_file = Path(base_directory or Path.cwd())/gaussian_file
            control_file = params.pop('control_file',None)
            if control_file is not None:
                if not isinstance(control_file,str) or not control_file:
                    raise ValueError('ReaxFF control_file must be a nonempty local path')
                control_file = Path(base_directory or Path.cwd())/control_file
            return ReaxFF.from_file(path,type_elements=mapping,control_file=control_file,gaussian_file=gaussian_file,**params)
        if style in ('rebo','airebo','airebo_morse','airebo_bc'):
            return STYLES[style].from_file(path,type_elements=mapping,**params)
        if style in ('meam','meam_ms'):
            parameter_file = params.pop('parameter_file',None)
            if parameter_file is not None:
                if not isinstance(parameter_file,str) or not parameter_file:
                    raise ValueError('MEAM parameter_file must be a nonempty local path')
                parameter_file = Path(base_directory or Path.cwd())/parameter_file
            return STYLES[style].from_files(path,parameter_file,type_elements=mapping,**params)
        if style == 'meam_spline':
            return SplineMEAM.from_file(path,type_elements=mapping,**params)
        if style == 'adp':
            if params:
                raise ValueError('ADP file accepts only type_elements')
            return ADP.from_file(path,type_elements=mapping)
        if style == 'eam':
            format_ = params.pop('format', 'setfl')
            array_options = {name: params.pop(name) for name in ('array_backend', 'skin') if name in params}
            if format_ != 'funcfl' and 'element' in params:
                raise ValueError('setfl and fs files use type_elements; element is for funcfl')
            element = params.pop('element', 'X')
            if params or format_ not in ('setfl','funcfl','fs'):
                raise ValueError('EAM file accepts format, element and type_elements')
            if format_ == 'funcfl':
                return replace(EAM.from_funcfl(path,element=element,type_elements=mapping), **array_options)
            return replace(EAM.from_setfl(path,type_elements=mapping,fs=format_ == 'fs'), **array_options)
        if style in ('tersoff_modified','tersoff_modified_mixture'):
            if params.keys()-{'element','constant_term'}:
                raise ValueError('modified Tersoff files accept element or type_elements and constant_term')
            if style == 'tersoff_modified':
                if mapping or not isinstance(params.get('element'),str):
                    raise ValueError('single-element modified Tersoff file requires element')
                return TersoffModified.from_file(path,**params)
            if 'element' in params:
                raise ValueError('modified Tersoff mixture files use type_elements')
            return TersoffModifiedMixture.from_file(path,type_elements=mapping,**params)
        if style == 'tersoff_zbl':
            element = params.pop('element',None)
            if mapping or not isinstance(element,str) or params.keys()-{'bohr_radius','coulomb_constant'}:
                raise ValueError('single-element Tersoff/ZBL file requires element and optional unit constants')
            return TersoffZBL.from_file(path,element=element,**params)
        if style == 'tersoff_zbl_mixture':
            if params.keys()-{'bohr_radius','coulomb_constant'}:
                raise ValueError('Tersoff/ZBL mixture file accepts type_elements and optional unit constants')
            return TersoffZBLMixture.from_file(path,type_elements=mapping,**params)
        if style in ('stillinger_weber','tersoff'):
            element = params.pop('element', None)
            if params or mapping or not isinstance(element,str):
                raise ValueError('single-element covalent files require element')
            return STYLES[style].from_file(path,element=element)
        if style in ('stillinger_weber_mixture','tersoff_mixture'):
            if params:
                raise ValueError('covalent mixture files accept type_elements')
            return STYLES[style].from_file(path,type_elements=mapping)
        raise ValueError('this interaction style does not read a potential file')
    if params.get('special_bonds') is not None:
        params['special_bonds'] = _special_from_spec(params['special_bonds'])
    try:
        return STYLES[style](**params)
    except (TypeError, ValueError, IndexError, KeyError, OverflowError) as exc:
        raise ValueError(f'{style}: {exc}') from exc


def split_potentials(potentials):
    """Keep available optimized kernels and compose all other native terms."""
    potentials = tuple(potentials)
    names = {LennardJones: 'model', LennardJonesMixture: 'model', TabulatedPair: 'model',
             HarmonicBonds: 'bonds', HarmonicAngles: 'angles', FourierDihedrals: 'dihedrals'}
    if any(getattr(p,'force_modifier',False) for p in potentials):names={}
    result, additional = {}, []
    providers = [p for p in potentials if getattr(p,'equilibrates_charges',False)]
    if len(providers) > 1:
        raise ValueError('only one charge equilibration model may be used')
    for provider in providers:
        provider.validate_companions(potentials)
    for provider in potentials:
        if getattr(provider,'equilibrates_dipoles',False):
            provider.validate_companions(potentials)
    for potential in potentials:
        potential_spec(potential)  # Validate serializability before a run starts.
        key = names.get(type(potential))
        if key is not None and key not in result:
            result[key] = potential
        else:
            additional.append(potential)
    if additional:
        result['potentials'] = tuple(additional)
    return result


def validate_topology(potential, count):
    if type(potential) is ActivationSchedule:validate_topology(potential.model,count)
    if type(potential) is E3B:
        if any(not 0<=i<count for water in potential.waters for i in water):
            raise ValueError('E3B water IDs must refer to the imported system')
    if type(potential) is TIP4PCharges:
        if any(not 0<=i<count for water in potential.waters for i in water):
            raise ValueError('TIP4P water rows must refer to the imported system')
    if type(potential) is CMAP:
        if any(not 0<=i<count for row in potential.crossterms for i in row[:5]):
            raise ValueError('CMAP particle rows must refer to the imported system')
    if type(potential) is TholeCorrection:
        potential.special_bonds._validate_ids(range(count))
    if type(potential) is PeriodicImages and potential.image_special_bonds is not None:
        potential.image_special_bonds._validate_ids(range(count))
    typed = isinstance(potential, (_Typed, TypedBonds, TypedAngles, TypedDihedrals,
                                  CharmmDihedrals,CharmmForceSwitchDihedrals,TypedImpropers,UreyBradleyAngles,
                                  Class2Bonds,Class2Angles,Class2Dihedrals,Class2Impropers,
                                  Class2P6Angles,Class2XEAngles,Class2XEDihedrals,
                                  CosineSquaredAngles,CosineDeltaAngles,FourierAngles,ExpandedFENEBonds,
                                  CVFFImpropers,UmbrellaImpropers,FourierImpropers,
                                  DistanceImpropers,SquaredDistanceImpropers,_ProperDihedrals,
                                  CosinePeriodicAngles,CosineShiftAngles,CosineShiftExpAngles,CosineSquaredRestrictedAngles,
                                  GeneralizedFENEBonds,NonlinearBonds,ShiftedHarmonicBonds,CutShiftedHarmonicBonds,GaussianBonds,
                                  _BondedExpression))
    for name in ('bonds', 'angles', 'dihedrals', 'impropers'):
        for group in getattr(potential, name, ()):
            ids = group[:-1] if typed else group
            if any(type(i) is not int or not 0 <= i < count for i in ids):
                raise ValueError(f'particle rows must be integers from 0 through {count-1}')

"""Material-derived Hertz and DMT adhesion for modular sphere contacts."""

from dataclasses import dataclass,field
from math import isfinite,pi

from .granular_sds import GranularSDS,GranularSDSPlane
from .interactions import _number


class _MaterialLaw:
    def __post_init__(self):
        _number(self.young_modulus,'Young modulus',positive=True)
        _number(self.poisson_ratio,'Poisson ratio')
        _number(self.surface_energy,'surface energy',nonnegative=True)
        if not -1. < self.poisson_ratio < .5:
            raise ValueError('isotropic material Poisson ratio must lie strictly between -1 and one half')
        # Both the source's pair and wall helpers use the compliance of
        # two identical elastic materials, including for a fixed plane.
        E,nu = float(self.young_modulus),float(self.poisson_ratio)
        compliance = 2.*((1.-nu*nu)/E)
        if not 0. < compliance < float('inf'):
            raise ValueError('material compliance lies outside the finite range')
        effective = 1./compliance
        object.__setattr__(self,'_effective_modulus',effective)
        stiffness = (4./3)*effective
        if not isfinite(stiffness):
            raise ValueError('material contact stiffness exceeds the finite range')
        object.__setattr__(self,'normal_stiffness',stiffness)
        if self.tangential_stiffness is None:
            compliance = 4.*(2.-nu)*(1.+nu)/E
            if not 0. < compliance < float('inf'):
                raise ValueError('material shear compliance lies outside the finite range')
            object.__setattr__(self,'tangential_stiffness',8./compliance)
        if self.surface_energy and (self.limit_damping or self.damping in ('tsuji','coeff_restitution')):
            raise ValueError('adhesive contacts are incompatible with damping limits or restitution-derived damping')
        super().__post_init__()

    def _normal_response(self,overlap,reff,meff,normal_speed):
        a,fn,energy,critical,prefactor = super()._normal_response(overlap,reff,meff,normal_speed)
        if self.surface_energy:
            pull = 4.*pi*self.surface_energy*reff
            elastic = self.normal_stiffness*a*overlap
            fn -= pull
            energy -= pull*overlap
            # Adhesive critical loading uses elastic force plus twice
            # pull-off, not the damped total-force magnitude.
            critical = abs(elastic+pull)
        return a,fn,energy,critical,prefactor


@dataclass(frozen=True)
class MaterialContact(_MaterialLaw,GranularSDS):
    """Identical isotropic materials: Hertz, or DMT when surface_energy>0."""

    normal_stiffness: float = field(default=0.,init=False)
    method: str = field(default='hertz',init=False)
    tangential: str = 'mindlin'
    young_modulus: float = 1e4
    poisson_ratio: float = .3
    surface_energy: float = 0.
    _effective_modulus: float = field(init=False,repr=False,compare=False)


@dataclass(frozen=True)
class MaterialPlane(_MaterialLaw,GranularSDSPlane):
    """Fixed plane with the same elastic-material compliance convention."""

    normal_stiffness: float = field(default=0.,init=False)
    method: str = field(default='hertz',init=False)
    tangential: str = 'mindlin'
    young_modulus: float = 1e4
    poisson_ratio: float = .3
    surface_energy: float = 0.
    _effective_modulus: float = field(init=False,repr=False,compare=False)

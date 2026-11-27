"""Finite-cutoff lattice-image sums around registered central pair kernels."""

from dataclasses import dataclass,field

from .potentials import _VirialPotential,LennardJones,LennardJonesMixture,TabulatedPair
from .interactions import Morse,Buckingham,Yukawa,SoftPair
from .class2 import Class2LennardJones
from .electrostatics import Coulomb


IMAGE_PAIR_TYPES = (LennardJones,LennardJonesMixture,TabulatedPair,Morse,Buckingham,Yukawa,
                    SoftPair,Class2LennardJones,Coulomb)


class _ImageState:
    # A local read-only view selects image enumeration for this one model.
    # Original state, other potentials and reusable neighbor caches are untouched.
    _sum_periodic_images = True

    def __init__(self,state,limit):
        self._original = state
        self._image_limit = limit

    def __getattr__(self,name):
        return getattr(self._original,name)


@dataclass(frozen=True)
class PeriodicImages(_VirialPotential):
    """Sum every image inside a central pair model's finite cutoff.

    Self images add energy and cell virial, with zero center force.
    Molecular exclusions are rejected until image-resolved topology exists.
    """

    pair: object = field(default_factory=LennardJones)
    max_images: int = 100000

    def __post_init__(self):
        if type(self.pair) not in IMAGE_PAIR_TYPES:
            raise ValueError('periodic images require a supported finite-cutoff central pair model')
        if self.pair.special_bonds is not None:
            raise ValueError('periodic images require image-resolved molecular exclusions; special_bonds is not supported')
        if type(self.max_images) is not int or self.max_images <= 0:
            raise ValueError('max_images must be a positive integer')

    @property
    def uses_charges(self):
        return bool(getattr(self.pair,'uses_charges',False))

    def _evaluate(self,state,tally):
        return self.pair._evaluate(_ImageState(state,self.max_images),tally)

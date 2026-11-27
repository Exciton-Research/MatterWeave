"""JKR tensile bridges with source pull-off and a scaled contact-radius solve."""

from dataclasses import dataclass
from functools import lru_cache
from math import exp,isfinite,log,pi,sqrt

from .granular_material import MaterialContact,MaterialPlane
from .interactions import _number


_PULL_RADIUS = (9./16)**(1./3)
_PULL_GAP = sqrt(_PULL_RADIUS)-_PULL_RADIUS**2


@lru_cache(maxsize=4096)
def _scales(E,gamma,R):
    # a0 is the finite contact radius at zero geometric overlap. Its
    # squared-radius length d0 avoids squaring dimensional small numbers.
    logarithm = (log(4.*pi)+log(gamma)+2.*log(R)-log(E))/3.
    try:
        a0,d0 = exp(logarithm),exp(2.*logarithm-log(R))
    except OverflowError as error:
        raise ValueError('JKR contact scales exceed the finite range') from error
    if not a0 > 0. or not d0 > 0.:
        raise ValueError('JKR contact scales are too small to resolve')
    return a0,d0


class _JKRNormal:
    jkr = True

    def __post_init__(self):
        _number(self.surface_energy,'JKR surface energy',positive=True)
        super().__post_init__()

    def _contact_extension(self,reff):
        return _PULL_GAP*_scales(self._effective_modulus,self.surface_energy,reff)[1]

    def _touches(self,overlap,reff,remembered):
        return overlap > 0. or (remembered and overlap > -self._contact_extension(reff))

    def contact_radius(self,overlap,reff):
        """Stable high-radius JKR branch inside the retained-contact interval."""
        _number(overlap,'JKR overlap')
        _number(reff,'JKR effective radius',positive=True)
        a0,d0 = _scales(self._effective_modulus,self.surface_energy,reff)
        if overlap < -_PULL_GAP*d0:
            raise ValueError('JKR overlap lies beyond the pull-off gap')
        length = max(d0,overlap)
        ratio = d0/length
        target = overlap/length
        coefficient = ratio**.75
        lo = (_PULL_RADIUS if overlap < 0. else 1.)*sqrt(ratio)
        if overlap >= 0.:
            lo = max(lo,sqrt(target))
        hi = 2.
        for iteration in range(64):
            mid = (lo+hi)*.5
            if mid == lo or mid == hi:
                break
            residual = mid*mid-coefficient*sqrt(mid)-target
            if residual < 0.:
                lo = mid
            else:
                hi = mid
        radius = sqrt(reff)*sqrt(length)*((lo+hi)*.5)
        if not isfinite(radius) or radius <= 0.:
            raise ValueError('JKR contact radius lies outside the finite range')
        return radius

    def _normal_response(self,overlap,reff,meff,normal_speed):
        a = self.contact_radius(overlap,reff)
        E,gamma = self._effective_modulus,self.surface_energy
        hertz = self.normal_stiffness*a*a*(a/reff)
        attraction = 4.*sqrt(pi*gamma*E)*a*sqrt(a)
        elastic = hertz-attraction
        prefactor = self._damping_prefactor(a,meff)
        fn = elastic-prefactor*normal_speed
        critical = abs(elastic+6.*pi*gamma*reff)
        length = a*(a/reff)
        energy = (.4*hertz-(2./3)*attraction)*length+2.*pi*gamma*a*a
        return a,fn,energy,critical,prefactor


@dataclass(frozen=True)
class JKRContact(_JKRNormal,MaterialContact):
    """Identical elastic spheres with history-retained tensile JKR contact."""

    surface_energy: float = .1


@dataclass(frozen=True)
class JKRPlane(_JKRNormal,MaterialPlane):
    """Fixed material plane with a tensile contact retained until pull-off."""

    surface_energy: float = .1

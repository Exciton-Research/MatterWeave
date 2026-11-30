"""MM3 anharmonic bonds with an explicit Angstrom length conversion."""

from dataclasses import dataclass
from math import isfinite

from .interactions import _number,_Typed,_typed_terms
from .polynomial_bonds import _PolynomialBond
from .potentials import HarmonicBonds


class _MM3Bond(_PolynomialBond):
    def __init__(self,bonds,k,reference,angstrom):
        self.bonds=HarmonicBonds(bonds,1.,1.).bonds
        _number(k,'MM3 bond strength');_number(reference,'MM3 bond reference')
        self.k,self.reference,self.angstrom=map(float,(k,reference,angstrom))

    def radial(self,r):
        if not self.k:return 0.,0.
        try:
            d=r-self.reference;x=d/self.angstrom;a=2.55;b=7./12.*a*a
            energy=((self.k*d)*d)*(1+x*(-a+b*x))
            force=-2*(self.k*d)*(1+x*(-1.5*a+2*b*x))
        except (OverflowError,ZeroDivisionError) as exc:raise ValueError('MM3 bond energy or force exceeds the finite range') from exc
        if not isfinite(energy) or not isfinite(force):raise ValueError('MM3 bond energy or force exceeds the finite range')
        return energy,force


@dataclass(frozen=True)
class MM3Bonds(_Typed):
    """Coefficients (type,K,r0), with angstrom in native length units."""
    bonds: tuple
    coefficients: tuple
    angstrom: float = 1.

    def __post_init__(self):
        _number(self.angstrom,'MM3 Angstrom length',positive=True)
        object.__setattr__(self,'angstrom',float(self.angstrom))
        topology,coefficients,terms=_typed_terms(self.bonds,self.coefficients,2,
            lambda bonds,k,reference:_MM3Bond(bonds,k,reference,self.angstrom))
        coefficients=tuple((label,float(k),float(reference)) for label,k,reference in coefficients)
        object.__setattr__(self,'bonds',topology);object.__setattr__(self,'coefficients',coefficients);object.__setattr__(self,'_terms',terms)

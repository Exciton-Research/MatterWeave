"""Planar wall energies defined by restricted mathematical expressions."""

from dataclasses import dataclass,field
from math import isfinite

from .expressions import RadialExpression
from .interactions import _number
from .walls import _PlanarGeometry


@dataclass(frozen=True)
class ExpressionWall(_PlanarGeometry):
    """A fixed wall with a user formula and analytic radial derivative."""

    expression: str
    face: str = 'zlo'
    position: float = 0.
    cutoff: float = 2.5
    parameters: tuple = ()
    cutoff_mode: str = 'energy_shift'
    particles: tuple = None
    virial_mode: str = 'wall'
    allow_periodic: bool = False
    _formula: object = field(init=False,repr=False,compare=False)
    _edge: tuple = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        self._validate_geometry()
        _number(self.cutoff,'expression wall cutoff',positive=True)
        object.__setattr__(self,'cutoff',float(self.cutoff))
        formula = RadialExpression(self.expression,self.parameters)
        object.__setattr__(self,'parameters',formula.parameters)
        object.__setattr__(self,'_formula',formula)
        # Bare expressions need not be defined exactly at the cutoff.
        edge = (formula.at(self.cutoff,self.cutoff,differentiate=self.cutoff_mode == 'force_shift')
                if self.cutoff_mode != 'none' else (0.,0.))
        object.__setattr__(self,'_edge',edge)

    def energy_force(self,distance,*,radius=None):
        _number(distance,'distance to expression wall',positive=True)
        r = float(distance)
        if r >= self.cutoff:
            return 0.,0.
        energy,gradient = self._formula.at(r,self.cutoff)
        if self.cutoff_mode != 'none':
            energy -= self._edge[0]
        if self.cutoff_mode == 'force_shift':
            energy -= (r-self.cutoff)*self._edge[1]
            gradient -= self._edge[1]
        if not isfinite(energy) or not isfinite(gradient):
            raise ValueError('wall expression shift exceeds the finite range')
        return energy,-gradient

"""Cosine-profile velocity amplitude, bias temperature and viscosity scaling."""

from dataclasses import dataclass
from itertools import islice
from math import cos,fsum,isfinite,pi,remainder

from .heat_flux import _contract
from .interactions import _number
from .kinetic_analysis import kinetic_analysis
from .structure import _group,_positive_integer


@dataclass(frozen=True)
class CosineFlowKinetics:
    """Current profile amplitude, full-State bias and thermal kinetic record."""
    amplitude: float
    bias: tuple
    thermal: object

    @property
    def ids(self):return self.thermal.ids
    @property
    def temperature(self):return self.thermal.temperature
    @property
    def energy(self):return self.thermal.energy
    @property
    def tensor(self):return self.thermal.tensor
    @property
    def degrees_of_freedom(self):return self.thermal.degrees_of_freedom
    @property
    def vector(self):return self.tensor+(self.amplitude,)


def cosine_flow_kinetics(state,*,ids=None,extra_dof=None,constraint_dof=None,
                         boltzmann=1.,max_atoms=1000000):
    """Measure V=2*sum(m*vx*cos(2*pi*z/Lz))/sum(m) and remove V*cos.

    Source viscosity/cos conventions: x velocity, Cartesian z coordinate,
    current cell z length, all three thermal axes and no extra removal for
    the fitted mode. Amplitude uses laboratory velocities and the fixed
    factor two, rather than a discrete least-squares normalization.
    """
    limit=_positive_integer(max_atoms,'max_atoms')
    if state.cell is None:raise ValueError('cosine flow requires a current cell')
    if ids is not None:
        try:ids=tuple(islice(iter(ids),limit+1))
        except TypeError as exc:raise ValueError('cosine flow selection requires particle IDs') from exc
    selected=_group(state,ids)
    if len(selected)>limit:raise ValueError('cosine flow selected group exceeds max_atoms')
    indices=tuple(sorted((i for i,pid in enumerate(state.ids) if pid in selected),key=lambda i:state.ids[i]));length=state.cell.lengths[2];factors={i:cos(2*pi*(remainder(state.positions[i][2],length)/length)) for i in indices};amplitude=0.
    if indices:
        masses=tuple(state.masses[i] for i in indices)
        try:mass=fsum(masses)
        except OverflowError:mass=None
        scale=max(masses);denominator=(mass,) if mass is not None and isfinite(mass) else (scale,fsum(m/scale for m in masses));amplitude=_contract(lambda:((2.,state.masses[i],state.velocities[i][0],factors[i]) for i in indices),denominator)
    bias=[(0.,)*3 for pid in state.ids]
    for i in indices:bias[i]=(_contract(lambda:iter(((amplitude,factors[i]),)),()),0.,0.)
    bias=tuple(bias);thermal=kinetic_analysis(state,ids=selected,bias=bias,extra_dof=extra_dof,constraint_dof=constraint_dof,boltzmann=boltzmann,max_atoms=limit)
    return CosineFlowKinetics(amplitude,bias,thermal)


def cosine_viscosity(amplitude,acceleration,density,length,*,conversion=1.):
    """Return signed eta=rho*A*(Lz/(2*pi))**2/V in explicit units.

    V is a nonzero measured/averaged velocity amplitude. This algebraic
    steady-response estimator does not establish convergence or extrapolate
    to zero drive; density and unit conversion are explicit positive inputs.
    """
    _number(amplitude,'cosine velocity amplitude');_number(acceleration,'cosine acceleration');_number(density,'cosine density',positive=True);_number(length,'cosine length',positive=True);_number(conversion,'cosine viscosity conversion',positive=True)
    if not amplitude:raise ValueError('cosine viscosity requires nonzero velocity amplitude')
    return _contract(lambda:iter(((float(density),float(acceleration),float(length),float(length),float(conversion)),)),(4.,pi,pi,float(amplitude)))

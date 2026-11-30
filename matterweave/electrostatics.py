"""Native charge interactions in reduced units, with tin-foil Ewald boundaries."""

from dataclasses import dataclass
from itertools import product
from math import cos, erfc, exp, fsum, isfinite, pi, sin, sqrt
from typing import Optional

from .core import Cell,Evaluation
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer, _COMPONENTS
from .special_bonds import SpecialBonds


def _add_pair(forces, tally, i, j, delta, radial):
    distance = sqrt(sum(d*d for d in delta))
    if distance == 0:
        raise ValueError('charged particles overlap')
    addition = tuple(radial*d/distance for d in delta)
    if i != j:
        for axis in range(3):
            forces[i][axis] += addition[axis]
            forces[j][axis] -= addition[axis]
    if tally is not None:
        _add_outer(tally, delta, addition)


def _ewald_state(state, background):
    cell = state.cell
    if cell is None or not all(cell.periodic) or not 0 < cell.volume < float('inf'):
        raise ValueError('Ewald electrostatics require a fully periodic cell with positive finite volume')
    qsum = fsum(state.charges)
    if abs(qsum) > 1e-12*max(1., fsum(abs(q) for q in state.charges)) and not background:
        raise ValueError('Ewald requires neutrality or neutralizing_background=true')
    return qsum


def _ewald_cell(state):
    # Checkpoints can restore an orthorhombic box as NumPy scalars. Python
    # and NumPy scalar sums use different rounding rules. Direct reciprocal
    # sums must use the same scalar arithmetic before and after restart.
    return Cell(tuple(map(float,state.cell.lengths)),tuple(map(float,state.cell.tilts)),state.cell.periodic)


def _validate_slab_factor(factor):
    if factor is not None:
        _number(factor, 'slab_factor', positive=True)
        if factor <= 1:
            raise ValueError('slab_factor must exceed one')


class _SlabState:
    # Only the reciprocal calculation sees the vacuum-extended periodic cell.
    # Real pairs and molecular corrections keep the physical open-z distance.
    def __init__(self, state, factor):
        self._original = state
        cell = state.cell
        lengths = tuple(map(float, cell.lengths))
        self.cell = Cell((lengths[0], lengths[1], lengths[2]*factor),
                         tuple(map(float, cell.tilts)))
        self._slab = True

    def __getattr__(self, name):
        return getattr(self._original, name)


def _ewald_geometry(state, factor):
    if factor is None:
        return state
    cell = state.cell
    if cell is None or cell.periodic != (True, True, False):
        raise ValueError('slab electrostatics require periodic x/y and open z')
    if cell.tilts[1] != 0 or cell.tilts[2] != 0:
        raise ValueError('slab electrostatics allow only xy tilt')
    if any(not 0 <= p[2] <= cell.lengths[2] for p in state.positions):
        raise ValueError('slab particles must remain inside the physical z bounds')
    if getattr(state, '_sum_periodic_images', False):
        raise ValueError('slab electrostatics do not support PeriodicImages')
    return _SlabState(state, factor)


def _slab_correction(state, qsum, dielectric, forces, tally):
    # Yeh-Berkowitz with the nonneutral Ballenegger extension. Centering z
    # avoids cancellation under common translations; Q*M2 and Q^2*Lz^2/12
    # make both energy and forces independent of that choice of origin.
    center = float(state._original.cell.lengths[2])/2
    z = [float(p[2])-center for p in state.positions]
    moment = fsum(q*x for q, x in zip(state.charges, z))
    second = fsum(q*x*x for q, x in zip(state.charges, z))
    coefficient = 2*pi/(state.cell.volume*dielectric)
    energy = coefficient*(moment*moment-qsum*second-qsum*qsum*state.cell.lengths[2]**2/12)
    for row, q, x in zip(forces, state.charges, z):
        row[2] -= 2*coefficient*q*(moment-qsum*x)
    if tally is not None:
        # Derivatives at fixed fractional coordinates and fixed slab_factor.
        # All allowed xy shears leave the slab-normal moments unchanged.
        tally[0] += energy
        tally[1] += energy
        tally[2] -= energy
    if not isfinite(energy):
        raise ValueError('slab electrostatic energy exceeds the finite range')
    return energy


def _ewald_real(state, cutoff, alpha, dielectric, forces, tally):
    energy = 0.
    real_state = state._original if getattr(state, '_slab', False) else state
    for i, j, delta, squared in neighbor_pairs(real_state, cutoff):
        charge = state.charges[i]*state.charges[j]/dielectric
        if charge == 0:
            continue
        r = sqrt(squared)
        if r == 0:
            raise ValueError('charged particles overlap')
        value = erfc(alpha*r)/r
        energy += charge*value
        radial = charge*(value/r+2*alpha/sqrt(pi)*exp(-(alpha*r)**2)/r)
        _add_pair(forces, tally, i, j, delta, radial)
    return energy


def _ewald_finish(state, alpha, dielectric, qsum, special, energy, forces, tally):
    energy -= alpha/sqrt(pi)*fsum(q*q for q in state.charges)/dielectric
    background = -pi*qsum*qsum/(2*alpha*alpha*state.cell.volume*dielectric)
    energy += background
    if tally is not None:
        for axis in range(3):
            tally[axis] += background
    if special is not None:
        special._validate_ids(state.ids)
        index = {pid:i for i,pid in enumerate(state.ids)}
        # The topology stores both directions. Visit only stored exclusions,
        # in the same particle order as the direct pair sum, rather than N^2.
        weighted = sorted((index[a],index[b],w) for (a,b),w in special._coul_weights.items()
                          if index[a] < index[b])
        for i,j,weight in weighted:
            charge = (weight-1)*state.charges[i]*state.charges[j]/dielectric
            if charge == 0:
                continue
            delta = state.displacement(i,j)
            r = sqrt(sum(v*v for v in delta))
            if r == 0:
                raise ValueError('excluded charged particles overlap')
            energy += charge/r
            _add_pair(forces,tally,i,j,delta,charge/r**2)
    if not isfinite(energy):
        raise ValueError('electrostatic energy exceeds the finite range')
    return energy


@dataclass(frozen=True)
class Coulomb(_VirialPotential):
    """Cut Coulomb, Debye screening, or damped shifted-force electrostatics.

    Charges live on State/Frame. The Coulomb conversion constant is one;
    dielectric divides all energies, forces and virials. DSF includes its
    charge-square self term, as does LAMMPS coul/dsf.
    """
    uses_charges = True
    cutoff: float = 2.5
    method: str = 'cut'
    dielectric: float = 1.
    kappa: float = 0.
    alpha: float = .2
    special_bonds: SpecialBonds | None = None

    def __post_init__(self):
        _number(self.cutoff, 'cutoff', positive=True)
        _number(self.dielectric, 'dielectric', positive=True)
        _number(self.kappa, 'kappa', nonnegative=True)
        _number(self.alpha, 'alpha', nonnegative=True)
        if self.method not in ('cut', 'debye', 'dsf'):
            raise ValueError('Coulomb method must be cut, debye, or dsf')
        if self.special_bonds is not None and not isinstance(self.special_bonds, SpecialBonds):
            raise ValueError('expected a SpecialBonds topology')

    def _evaluate(self, state, tally):
        forces, energy = [[0.,0.,0.] for _ in state.ids], 0.
        special = self.special_bonds
        if special:
            special._validate_ids(state.ids)
        a, rc = self.alpha, self.cutoff
        if self.method == 'dsf':
            edge = erfc(a*rc)/rc
            edge_force = edge/rc+2*a/sqrt(pi)*exp(-(a*rc)**2)/rc
            energy = -(a/sqrt(pi)+.5*(edge+rc*edge_force))*fsum(q*q for q in state.charges)/self.dielectric
        for i, j, delta, squared in neighbor_pairs(state, rc):
            charge = state.charges[i]*state.charges[j]/self.dielectric
            if charge == 0:
                continue
            r = sqrt(squared)
            if r == 0:
                raise ValueError('charged particles overlap')
            weight = special._coul_weights.get((state.ids[i], state.ids[j]), 1.) if special else 1.
            if self.method == 'dsf':
                value = erfc(a*r)/r
                force = value/r+2*a/sqrt(pi)*exp(-(a*r)**2)/r
                energy += charge*(value-edge+(r-rc)*edge_force-(1-weight)/r)
                radial = charge*(force-edge_force-(1-weight)/r**2)
            else:
                screening = exp(-self.kappa*r) if self.method == 'debye' else 1.
                kappa = self.kappa if self.method == 'debye' else 0.
                energy += weight*charge*screening/r
                radial = weight*charge*screening*(kappa+1/r)/r
            _add_pair(forces, tally, i, j, delta, radial)
        return Evaluation(energy, tuple(map(tuple, forces)))


@dataclass(frozen=True)
class Ewald(_VirialPotential):
    """Direct Ewald sum with explicit splitting and reciprocal cutoff.

    Cubic integer reciprocal range [-kmax,kmax]^3, fully periodic cells,
    conducting external boundary. slab_factor instead selects open-z slabs
    with vacuum extension and a Yeh-Berkowitz correction. Nonneutral cells
    require an explicit neutralizing background. This solver does not use an FFT.
    """
    uses_charges = True
    cutoff: float = 3.
    alpha: float = .8
    kmax: int = 7
    dielectric: float = 1.
    neutralizing_background: bool = False
    special_bonds: SpecialBonds | None = None
    slab_factor: Optional[float] = None

    def __post_init__(self):
        for name in ('cutoff', 'alpha', 'dielectric'):
            _number(getattr(self, name), name, positive=True)
        if type(self.kmax) is not int or self.kmax < 1:
            raise ValueError('Ewald kmax must be a positive integer')
        if type(self.neutralizing_background) is not bool:
            raise ValueError('neutralizing_background must be a boolean')
        if self.special_bonds is not None and not isinstance(self.special_bonds, SpecialBonds):
            raise ValueError('expected a SpecialBonds topology')
        _validate_slab_factor(self.slab_factor)

    def _evaluate(self, state, tally):
        state = _ewald_geometry(state, self.slab_factor)
        qsum = _ewald_state(state,self.neutralizing_background)
        cell = _ewald_cell(state)
        forces, energy = [[0.,0.,0.] for _ in state.ids], 0.
        a = self.alpha
        energy = _ewald_real(state,self.cutoff,a,self.dielectric,forces,tally)
        prefactor = 2*pi/(cell.volume*self.dielectric)
        fractional = [tuple(f % 1. for f in cell.fractional(pos)) for pos in state.positions]
        # Half of reciprocal space; +/- k give equal energy and force.
        for indices in product(range(-self.kmax, self.kmax+1), repeat=3):
            if indices == (0,0,0) or next(n for n in indices if n) < 0:
                continue
            k = cell.reciprocal(indices)
            squared = sum(v*v for v in k)
            phase = [2*pi*sum(n*f for n, f in zip(indices, pos)) for pos in fractional]
            re = fsum(q*cos(t) for q, t in zip(state.charges, phase))
            im = fsum(q*sin(t) for q, t in zip(state.charges, phase))
            coefficient = 2*prefactor*exp(-squared/(4*a*a))/squared
            contribution = coefficient*(re*re+im*im)
            energy += contribution
            for i, (q, t) in enumerate(zip(state.charges, phase)):
                scale = 2*coefficient*q*(re*sin(t)-im*cos(t))
                for axis in range(3):
                    forces[i][axis] += scale*k[axis]
            if tally is not None:
                for index, (i, j) in enumerate(_COMPONENTS):
                    tally[index] += contribution*((1. if i == j else 0.)-
                        2*k[i]*k[j]*(1/squared+1/(4*a*a)))
        energy = _ewald_finish(state,a,self.dielectric,qsum,self.special_bonds,energy,forces,tally)
        if self.slab_factor is not None:
            energy += _slab_correction(state,qsum,self.dielectric,forces,tally)
        return Evaluation(energy, tuple(map(tuple, forces)))

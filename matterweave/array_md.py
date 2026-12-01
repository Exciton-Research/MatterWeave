"""Single-node, threaded dynamics for particles in a periodic box."""

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import product
import json
from math import isfinite, prod

import numpy as np

from .core import Cell, State, Evaluation, evaluate, particle_type
from .integrators import CustomIntegrator, IntegrationContext, _encode_state
from .registered_integrators import RegisteredIntegrator,builtin_from_phase
from .nhchains import NoseHoover, _NVTIntegrator
from .npt import (AxisNPT,AnisotropicNPT, IsotropicNPT, StressNPT, TriclinicNPT, _AnisotropicIntegrator,_AxisIntegrator,
                  _IsotropicIntegrator, _StressIntegrator, _TriclinicIntegrator, _Rates)
from .pressure import PressureTensor, _COMPONENTS, _from_moments
from .potentials import (FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones,
                         LennardJonesMixture, TabulatedPair, _hermite, _lj_parameters, _quadratic_lj, _torsion)
from .thermostat import Langevin
from .drude_thermostat import DrudeLangevin


@dataclass(frozen=True)
class RunSettings:
    box: np.ndarray
    masses: np.ndarray
    model: LennardJones | LennardJonesMixture | TabulatedPair | None
    bonds: HarmonicBonds | None
    dt: float
    angles: HarmonicAngles | None = None
    dihedrals: FourierDihedrals | None = None
    extra_potential_names: tuple[str, ...] = ()
    thermostat: Langevin | None = None
    npt: IsotropicNPT | None = None
    integrator_name: str | None = None
    nvt: NoseHoover | None = None
    potentials: tuple = ()
    cell: Cell | None = None
    constraints: object = None


@dataclass(frozen=True)
class Frame:
    step: int
    positions: np.ndarray
    velocities: np.ndarray
    forces: np.ndarray
    potential_energy: float
    kinetic_energy: float
    settings: RunSettings | None = None
    neighbors_rebuilt: bool = False
    types: np.ndarray | None = None
    pressure_tensor: PressureTensor | None = None
    npt_rates: _Rates | None = None
    integrator_state: str | None = None
    chain_state: str | None = None
    protocol_state: str | None = None
    extended_energy: float | None = None
    charges: np.ndarray | None = None
    removed_dof: int = 0
    constraint_forces: np.ndarray | None = None
    radii: np.ndarray | None = None
    angular_velocities: np.ndarray | None = None
    torques: np.ndarray | None = None
    rotational_kinetic_energy: float = 0.
    integration_virial: tuple | None = None
    contact_history: tuple = ()
    semiaxes: np.ndarray | None = None
    quaternions: np.ndarray | None = None
    angular_momenta: np.ndarray | None = None
    integration_virial_lower: tuple | None = None
    charge_velocities: object = None
    charge_kinetic_energy: float = 0.

    @property
    def translational_kinetic_energy(self):
        if self.radii is None and self.semiaxes is None:
            return self.kinetic_energy
        return float(.5*np.sum(self.settings.masses*np.sum(self.velocities*self.velocities,axis=1)))


class _Bins:
    """Sorted occupied cells. Space usage is independent of empty box volume."""

    def __init__(self, positions, box, radius, active=None):
        self.box = box
        # Wider bins preserve coverage. Bound their product so a flattened
        # cell index fits in np.intp even in a very large, mostly empty box.
        max_axis = (1 << ((np.iinfo(np.intp).bits - 1) // 3)) - 1
        with np.errstate(over="ignore"):
            self.counts = np.clip(box / radius, 1, max_axis).astype(np.intp)
        self.cells = np.minimum((positions % box / box * self.counts).astype(np.intp),
                                self.counts - 1)
        keys = np.ravel_multi_index(self.cells.T, self.counts)
        if active is None:
            self.order = keys.argsort(kind="stable")
            self.keys = keys[self.order]
        else:
            # Retain global particle indices while omitting sites with no
            # interaction in this pair model (for example, LJ-free hydrogens).
            indices = np.flatnonzero(active)
            selected = keys[indices]
            order = selected.argsort(kind="stable")
            self.order,self.keys = indices[order],selected[order]
        # Across a two-cell periodic axis the left and right neighbors coincide.
        self.offsets = tuple(product(*(range(min(3, int(n))) for n in self.counts)))

    def neighbors(self, positions, owners, radius, *, half=False):
        rows, partners = [], []
        center = self.cells[owners]
        for offset in self.offsets:
            cells = (center + offset - 1) % self.counts
            keys = np.ravel_multi_index(cells.T, self.counts)
            start = self.keys.searchsorted(keys)
            count = self.keys.searchsorted(keys, side="right") - start
            active = np.repeat(np.arange(len(owners)), count)
            ends = count.cumsum()
            indices = np.arange(len(active)) + np.repeat(start - (ends - count), count)
            other = self.order[indices]
            eligible = owners[active] < other if half else owners[active] != other
            active, other = active[eligible], other[eligible]
            delta = np.take(positions, owners[active], axis=0) - np.take(positions, other, axis=0)
            delta -= self.box * np.rint(delta / self.box)
            keep = np.einsum("ij,ij->i", delta, delta) < radius**2
            rows.append(active[keep])
            partners.append(other[keep])
        row, partner = np.concatenate(rows), np.concatenate(partners)
        # A fresh build on restart must accumulate each owner's forces in the
        # same order as a still-valid candidate list from an earlier step.
        order = np.lexsort((partner, row))
        return row[order], partner[order]


def _weighted_neighbors(owners, pairs, factors):
    row, partner = pairs
    keys = zip(owners[row].tolist(), partner.tolist())
    weights = np.fromiter((factors.get(key, 1.) for key in keys), np.float64, count=len(row))
    keep = weights != 0
    return row[keep], partner[keep], weights[keep]


def _pair_kernel(model):
    if isinstance(model, TabulatedPair):
        grid = np.asarray(model._squared)
        energies, scales = np.asarray(model.energies), np.asarray(model._scales)
        radii, radial = np.asarray(model.radii), np.asarray(model.forces)

        def table(squared, delta, weights=None):
            i = grid.searchsorted(squared, side="right") - 1
            if np.any(i < 0):
                raise ValueError("particle separation is below the first tabulated radius")
            t = (squared - grid[i]) / (grid[i+1] - grid[i])
            scale = (1-t) * scales[i] + t * scales[i+1]
            energy = (1-t) * energies[i] + t * energies[i+1]
            if model.interpolation == "hermite":
                radius = np.sqrt(squared)
                energy, force = _hermite(radius, radii[i], radii[i+1], energies[i], energies[i+1],
                                         radial[i], radial[i+1])
                scale = force/radius
            if weights is not None:
                scale *= weights
                energy *= weights
            delta *= scale[:, None]
            return energy.sum()

        return table

    epsilon, sigma_sq, _, shift = _lj_parameters(model.epsilon, model.sigma, model.cutoff)

    def lennard_jones(squared, delta, weights=None):
        return _lj_force(squared, delta, epsilon, sigma_sq, shift, weights,
                         model.cutoff**2 if model.cutoff_mode != "energy_shift" else None,
                         model.cutoff_mode == "quadratic_shift")
    return lennard_jones


def _lj_force(squared, delta, epsilon, sigma_sq, shift, weights=None, cutoff_sq=None,quadratic_shift=False):
    with np.errstate(over="ignore", invalid="ignore"):
        r6 = (sigma_sq / squared)**3
        pair_energy = 4 * epsilon * r6 * (r6 - 1) - shift
        virial = 24 * epsilon * r6 * (2*r6 - 1)
        if quadratic_shift:
            pair_energy,virial = _quadratic_lj(r6,squared/cutoff_sq,(cutoff_sq-squared)/cutoff_sq,epsilon)
        elif cutoff_sq is not None:
            radius, cutoff = np.sqrt(squared), np.sqrt(cutoff_sq)
            c6 = (sigma_sq/cutoff_sq)**3
            at_cutoff = 24*epsilon*c6*(2*c6-1)/cutoff
            pair_energy += (radius-cutoff)*at_cutoff
            virial -= radius*at_cutoff
        if weights is not None:
            pair_energy *= weights
            virial *= weights
        energy = pair_energy.sum()
        scale = virial / squared
        # The force can fit in float64 even when force divided by r overflows.
        large = ~np.isfinite(scale)
        if large.any():
            distance = np.sqrt(squared[large])
            delta[large] /= distance[:, None]
            scale[large] = virial[large] / distance
            if not np.isfinite(scale[large]).all():
                raise ValueError("Lennard-Jones force exceeds the finite range")
        delta *= scale[:, None]
    return energy


class _MixtureKernel:
    def __init__(self, model, types):
        labels, rows = np.unique(types, return_inverse=True)
        model._check_types(labels)
        self.rows = rows
        self.params = np.array([[model._parameters[a, b] for b in labels] for a in labels])

    def parameters(self, first, second):
        return self.params[self.rows[first], self.rows[second]].T


def _outer_sum(displacements, forces):
    matrix = np.einsum("ni,nj->ij", displacements, forces)
    return np.array([matrix[i, j] for i, j in _COMPONENTS])


def _pair_forces(positions, owners, pairs, box, model, kernel, tally):
    row, partner = pairs[:2]
    delta = np.take(positions, owners[row], axis=0)
    delta -= np.take(positions, partner, axis=0)
    wrapped = delta / box
    np.rint(wrapped, out=wrapped)
    wrapped *= box
    delta -= wrapped
    squared = np.einsum("ij,ij->i", delta, delta)
    if isinstance(kernel, _MixtureKernel):
        epsilon, sigma_sq, cutoff_sq, shift = kernel.parameters(owners[row], partner)
        inside = (squared < cutoff_sq) & (epsilon != 0)
    else:
        inside = squared < model.cutoff * model.cutoff
        if isinstance(model,LennardJones) and model.epsilon == 0:
            inside &= False
    weights = pairs[2][inside] if len(pairs) == 3 else None
    row, partner = row[inside], partner[inside]
    delta, squared = delta[inside], squared[inside]
    if tally is not None:
        displacement = delta.copy()  # The force kernel overwrites delta.
    if np.any(squared == 0):
        raise ValueError("interacting particles overlap")
    if isinstance(kernel, _MixtureKernel):
        energy = _lj_force(squared, delta, epsilon[inside], sigma_sq[inside], shift[inside], weights,
                           cutoff_sq[inside] if model.cutoff_mode != "energy_shift" else None,
                           model.cutoff_mode == "quadratic_shift")
    else:
        energy = kernel(squared, delta, weights)
    if tally is not None:
        tally += _outer_sum(displacement, delta)
    return row, partner, delta, float(energy)


def _block_force(positions, owners, pairs, box, model, kernel, pressure=False):
    tally = np.zeros(6) if pressure else None
    row, _, components, energy = _pair_forces(positions, owners, pairs, box, model, kernel, tally)
    forces = np.column_stack([np.bincount(row, components[:, axis], minlength=len(owners))
                              for axis in range(3)])
    if not np.isfinite(forces).all() or not isfinite(energy):
        raise ValueError("pair force or energy exceeds the finite range")
    if pressure:
        tally *= .5  # Each directed neighbor list contains both orders globally.
    return forces, 0.5 * energy, tally


def _half_list_forces(x, blocks, candidates, box, model, kernel, tally):
    forces = np.zeros_like(x)
    energy = 0.
    for owners, pairs in zip(blocks, candidates):
        row, partner, components, contribution = _pair_forces(x, owners, pairs, box, model, kernel, tally)
        # Pairs are sorted by (i, j), i < j. Apply lower-index neighbors
        # first to preserve each particle's force summation order.
        first = owners[row]
        for axis in range(3):
            np.subtract.at(forces[:, axis], partner, components[:, axis])
            np.add.at(forces[:, axis], first, components[:, axis])
        energy += contribution
    return forces, energy


def _bond_forces(x, box, bonds, endpoints, forces, tally):
    first, second = endpoints
    delta = x[first] - x[second]
    delta -= box * np.rint(delta / box)
    if bonds.length == 0. or bonds.stiffness == 0.:
        contribution = -bonds.stiffness*delta
        if tally is not None:
            tally += _outer_sum(delta,contribution)
        np.add.at(forces,first,contribution)
        np.add.at(forces,second,-contribution)
        return .5*bonds.stiffness*np.einsum('ij,ij->',delta,delta)
    distance = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    if np.any(distance == 0):
        raise ValueError("bonded particles overlap")
    extension = distance - bonds.length
    contribution = (-bonds.stiffness * extension / distance)[:, None] * delta
    if tally is not None:
        tally += _outer_sum(delta, contribution)
    np.add.at(forces, first, contribution)
    np.add.at(forces, second, -contribution)
    return 0.5 * bonds.stiffness * np.dot(extension, extension)


def _angle_forces(x, box, angles, triplets, forces, tally):
    first, center, last = triplets
    a, b = x[first] - x[center], x[last] - x[center]
    a -= box * np.rint(a / box)
    b -= box * np.rint(b / box)
    ra, rb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    if np.any(ra == 0) or np.any(rb == 0):
        raise ValueError("angle has a zero-length arm")
    normal = np.cross(a, b)
    area = np.linalg.norm(normal, axis=1)
    theta = np.arctan2(area, np.einsum("ij,ij->i", a, b))
    deviation = theta - angles.theta0
    if np.any((area == 0) & (deviation != 0)):
        raise ValueError("bending force is undefined for a collinear angle away from equilibrium")
    # At a collinear equilibrium the torque and both endpoint forces are zero.
    np.divide(normal, area[:, None], out=normal, where=area[:, None] != 0)
    torque = angles.stiffness * deviation
    fi = (torque / ra)[:, None] * np.cross(normal, a / ra[:, None])
    fk = (torque / rb)[:, None] * np.cross(b / rb[:, None], normal)
    if tally is not None:
        tally += _outer_sum(a, fi) + _outer_sum(b, fk)
    np.add.at(forces, first, fi)
    np.add.at(forces, last, fk)
    np.add.at(forces, center, -(fi + fk))
    return 0.5 * angles.stiffness * np.dot(deviation, deviation)


def _langevin_update(bath, mass, count, dt):
    if isinstance(bath,DrudeLangevin):
        from types import SimpleNamespace
        ids = tuple(range(count))
        rows = bath._rows(ids)
        masses = tuple(map(float,np.broadcast_to(mass,(count,1))[:,0]))
        def apply_drude(forces,velocities,step):
            state = SimpleNamespace(ids=ids,masses=masses,velocities=velocities,step=step)
            forces[:] = bath._forces(state,forces,dt,rows)
        return apply_drude
    rows = slice(None)
    if bath.particles is not None:
        if any(i < 0 or i >= count for i in bath.particles):
            raise ValueError("Langevin particle rows must be within the array")
        rows = list(bath.particles)
    group_mass = mass if mass.size == 1 else mass[rows]
    drag = -group_mass / bath.damp
    root_mass = np.sqrt(group_mass)

    def apply(forces, velocities, step):
        group_v = velocities[rows]
        scale = bath._noise_scale(step, dt)
        if scale == 0:
            forces[rows] += drag * group_v
            return
        draws = np.frombuffer(bath._noise_bytes(step, len(group_v)), dtype="<u4").reshape(-1, 3)
        random_force = (root_mass * scale) * (draws / 2**32 - .5)
        forces[rows] += drag * group_v + random_force
        if bath.zero:
            forces[rows] -= random_force.mean(axis=0)
    return apply


def periodic_lj(positions, velocities, box, *, masses=1., types=None, model=None, dt=0.002,
                steps=20, workers=1, bonds: HarmonicBonds | None = None, start_step=0,
                angles: HarmonicAngles | None = None, dihedrals: FourierDihedrals | None = None,
                thermostat: Langevin | None = None, pressure=False, npt=None, nvt=None, integrator=None,
                charges=None, potentials=(), constraints=None):
    """Periodic dynamics with the default energy-shifted Lennard-Jones interaction."""
    model = LennardJones(skin=0.3) if model is None else model
    return periodic_md(positions, velocities, box, masses=masses, types=types, model=model, dt=dt, steps=steps,
                       workers=workers, bonds=bonds, start_step=start_step, angles=angles,
                       dihedrals=dihedrals, thermostat=thermostat, pressure=pressure, npt=npt, nvt=nvt,
                       integrator=integrator, charges=charges, potentials=potentials, constraints=constraints)


def periodic_md(positions, velocities, box, *, masses=1., types=None, model=None, dt=0.002,
                steps=20, workers=1, bonds: HarmonicBonds | None = None, start_step=0,
                angles: HarmonicAngles | None = None, dihedrals: FourierDihedrals | None = None,
                extra_potentials=None, thermostat: Langevin | None = None, pressure=False, npt=None,
                integrator=None, nvt=None, _restart_forces=None, _npt_rates=None, _integrator_state=None,
                _chain_state=None, charges=None, potentials=(), constraints=None,
                radii=None, angular_velocities=None, _restart_torques=None,
                _restart_virial=None, _restart_energy=None,contact_history=(),
                semiaxes=None,quaternions=None,angular_momenta=None,_restart_virial_lower=None,charge_velocities=None):
    """Yield independent float64 snapshots, including the initial configuration.

    Coordinates are unwrapped. Mass can be a scalar or a vector. The backend
    accepts LennardJones, LennardJonesMixture, TabulatedPair, or model=None.
    Optional types are positive integer labels in particle row order.
    Each named function in extra_potentials takes read-only positions and box
    lengths and returns (total potential energy, N by 3 Cartesian forces).
    IsotropicNPT rescales lengths together; AnisotropicNPT controls each
    length independently. Both rescale positions about the origin. With NPT or
    pressure=True, each callback must also return six virial components,
    or nine when the lower tensor differs from the upper components.
    CustomIntegrator supplies fixed-cell initial/final integration hooks and
    JSON state, preserved in each frame for checkpointing.
    Close a partially consumed generator to release its worker pool immediately.
    """
    potentials=tuple(potentials)
    from .brownian_body import BrownianBodyIntegrator,body_frames
    if isinstance(integrator,BrownianBodyIntegrator):
        if (any(value is not None for value in (radii,angular_velocities,thermostat,npt,nvt,constraints,_npt_rates,_chain_state)) or extra_potentials or contact_history):
            raise ValueError('Brownian bodies require fixed-cell native forces and exclusive integration control')
        yield from body_frames(positions,velocities,box,integrator=integrator,masses=masses,types=types,charges=charges,semiaxes=semiaxes,quaternions=quaternions,angular_momenta=angular_momenta,charge_velocities=charge_velocities,model=model,bonds=bonds,angles=angles,dihedrals=dihedrals,potentials=potentials,dt=dt,steps=steps,start_step=start_step,workers=workers,pressure=pressure,phase=_integrator_state,restart_forces=_restart_forces,restart_torques=_restart_torques,restart_virial=_restart_virial,restart_energy=_restart_energy,restart_virial_lower=_restart_virial_lower)
        return
    if isinstance(npt,AxisNPT) and isinstance(box,Cell):
        box = Cell(tuple(map(float,box.lengths)),tuple(map(float,box.tilts)),box.periodic)
    if semiaxes is not None or quaternions is not None or angular_momenta is not None:
        if (any(p is not None for p in (radii,angular_velocities,integrator))
                or extra_potentials or contact_history):
            raise ValueError('ellipsoid dynamics requires native potentials and its ordinary integrator')
        from .array_aspheres import ellipsoid_frames
        yield from ellipsoid_frames(positions,velocities,box,masses=masses,types=types,model=model,
            dt=dt,steps=steps,workers=workers,bonds=bonds,angles=angles,dihedrals=dihedrals,
            start_step=start_step,charges=charges,potentials=potentials,semiaxes=semiaxes,
            quaternions=quaternions,angular_momenta=angular_momenta,pressure=pressure,
            restart_forces=_restart_forces,restart_torques=_restart_torques,
            restart_virial=_restart_virial,restart_energy=_restart_energy,nvt=nvt,npt=npt,npt_rates=_npt_rates,
            chain_state=_chain_state,restart_virial_lower=_restart_virial_lower,thermostat=thermostat,constraints=constraints,
            charge_velocities=charge_velocities)
        return
    if radii is not None or angular_velocities is not None:
        if integrator is not None or extra_potentials:
            raise ValueError('sphere array dynamics requires native potentials and its ordinary integrator')
        from .array_spheres import sphere_frames
        yield from sphere_frames(positions,velocities,box,masses=masses,types=types,model=model,
            dt=dt,steps=steps,workers=workers,bonds=bonds,angles=angles,dihedrals=dihedrals,
            start_step=start_step,charges=charges,potentials=potentials,radii=radii,
            angular_velocities=angular_velocities,pressure=pressure,restart_forces=_restart_forces,
            restart_torques=_restart_torques,restart_virial=_restart_virial,restart_energy=_restart_energy,
            contact_history=contact_history,nvt=nvt,thermostat=thermostat,chain_state=_chain_state,
            npt=npt,npt_rates=_npt_rates,restart_virial_lower=_restart_virial_lower,constraints=constraints,
            charge_velocities=charge_velocities)
        return
    if contact_history or _restart_torques is not None:
        raise ValueError('saved sphere integration values require sphere radii')
    x = np.array(positions, dtype=np.float64, copy=True)
    v = np.array(velocities, dtype=np.float64, copy=True)
    cell = box if isinstance(box, Cell) else None
    triclinic_npt = isinstance(npt,TriclinicNPT)
    axis_npt = isinstance(npt,AxisNPT)
    changing_tilts=any(getattr(p,'changes_cell_tilts',False) for p in potentials)
    if (triclinic_npt or changing_tilts) and cell is None:
        cell = Cell(box)
    general_cell = changing_tilts or triclinic_npt or (cell is not None and (any(cell.tilts) or not all(cell.periodic)))
    box = np.array(cell.lengths if cell is not None else box, dtype=np.float64, copy=True)
    mass = np.array(masses, dtype=np.float64, copy=True)
    if model is not None and not isinstance(model, (LennardJones, LennardJonesMixture, TabulatedPair)):
        raise ValueError("expected a LennardJones, LennardJonesMixture, or TabulatedPair model")
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or x.shape != v.shape:
        raise ValueError("expected matching nonempty N by 3 positions and velocities")
    if types is None:
        types = np.broadcast_to(np.int64(1), (len(x),))
    elif isinstance(types, np.ndarray):
        if (types.shape != (len(x),) or types.dtype.kind not in "iu" or
                types.min() < 1 or int(types.max()) >= 2**63):
            raise ValueError("expected one positive signed 64-bit integer type per particle")
        types = types.astype(np.int64, copy=True)
    else:
        types = np.array([particle_type(t) for t in types], dtype=np.int64)
        if types.shape != (len(x),):
            raise ValueError("expected one type per particle")
    types.flags.writeable = False
    if charges is not None and np.asarray(charges).dtype.kind not in 'fiu':
        raise ValueError('charges must be finite numbers')
    charge = np.zeros(len(x)) if charges is None else np.array(charges, dtype=np.float64, copy=True)
    if charge.shape != (len(x),) or not np.isfinite(charge).all():
        raise ValueError('expected one finite charge per particle')
    charge.flags.writeable = False
    if not np.isfinite(x).all() or not np.isfinite(v).all():
        raise ValueError("positions and velocities must be finite")
    if mass.shape not in ((), (len(x),)) or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("expected positive finite masses")
    if box.shape != (3,) or not np.isfinite(box).all() or min(box) <= 0:
        raise ValueError("expected three positive finite box lengths")
    widths = [h for h, p in zip(cell.face_heights, cell.periodic) if p] if general_cell else list(box)
    if model is not None and widths and min(widths) < 2 * model.cutoff:
        raise ValueError("expected three finite box lengths at least twice the cutoff")
    if not isfinite(dt) or dt <= 0 or not isinstance(steps, int) or steps < 0:
        raise ValueError("expected a positive finite timestep and nonnegative integer steps")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if model is not None and not general_cell and model.search not in ("auto", "cell"):
        raise ValueError("the array backend uses cell search")
    if bonds is not None:
        indices = np.asarray(bonds.bonds)
        if indices.size and (indices.dtype.kind not in "iu" or
                             indices.min() < 0 or indices.max() >= len(x)):
            raise ValueError("bond endpoints must be particle row indices")
        endpoints = indices.astype(np.intp).reshape(-1, 2).T
    if angles is not None:
        if any(i < 0 or i >= len(x) for triplet in angles.angles for i in triplet):
            raise ValueError("angle endpoints and vertices must be particle row indices")
        triplets = np.asarray(angles.angles, dtype=np.intp).reshape(-1, 3).T
    if dihedrals is not None:
        if any(i < 0 or i >= len(x) for group in dihedrals.dihedrals for i in group):
            raise ValueError("dihedral indices must be particle row indices")
        quartets = np.asarray(dihedrals.dihedrals, dtype=np.intp).reshape(-1, 4).T
    if not isinstance(start_step, int) or start_step < 0:
        raise ValueError("start_step must be a nonnegative integer")
    box.flags.writeable = False
    mass.flags.writeable = False
    if extra_potentials is None:
        extra_potentials = {}
    if not isinstance(extra_potentials, Mapping):
        raise ValueError("extra_potentials must map names to functions")
    extra_terms = tuple(extra_potentials.items())
    if any(not isinstance(name, str) or not name or not callable(fn) for name, fn in extra_terms):
        raise ValueError("each extra potential needs a nonempty name and a callable function")
    if thermostat is not None and not isinstance(thermostat, Langevin):
        raise ValueError("expected a Langevin thermostat")
    if thermostat is not None and thermostat.angmom is not None:
        raise ValueError('Langevin angmom requires ellipsoid angular momenta')
    if thermostat is not None and thermostat.omega:
        raise ValueError('Langevin omega requires sphere radii and angular velocities')
    if npt is not None and (not isinstance(npt, IsotropicNPT) or thermostat is not None):
        raise ValueError("supply one NPT ensemble or a Langevin thermostat")
    if nvt is not None and (not isinstance(nvt, NoseHoover) or thermostat is not None or npt is not None):
        raise ValueError("supply one NoseHoover NVT, IsotropicNPT, or Langevin thermostat")
    if npt is not None and not 0 < prod(map(float, box)) < float("inf"):
        raise ValueError("NPT requires a positive finite box volume")
    if triclinic_npt and not all(cell.periodic):
        raise ValueError('triclinic NPT requires a fully periodic cell')
    if axis_npt:
        npt.validate_cell(cell or Cell(box))
    if npt is not None and general_cell and not (triclinic_npt or axis_npt):
        raise ValueError('NPT currently requires a fully periodic orthorhombic cell')
    removed_dof = 0
    if constraints is not None:
        from .constraints import Rattle
        from .array_constraints import _ArrayRattle
        if not isinstance(constraints,Rattle) or any(p is not None for p in (npt,integrator)):
            raise ValueError('RATTLE supports fixed-cell NVE, Nose-Hoover NVT and Langevin')
        removed_dof = len(constraints.bonds)
        constraint_mass = np.broadcast_to(mass, (len(x),))
        constraint_cell = cell if general_cell else Cell(box)
        constraint_solver = _ArrayRattle(constraints,constraint_mass,constraint_cell,dt,range(len(x)))
        x, _ = constraint_solver.positions(x,x,v)
        v = constraint_solver.velocities(x,v)
    from .native import potential_spec
    if removed_dof+getattr(npt or nvt or thermostat, 'extra_dof', 0) >= 3*len(x):
        raise ValueError('temperature control requires positive thermal degrees of freedom')
    potentials = tuple(potentials)
    reflectors = tuple(p for p in potentials if getattr(p,'reflects_particles',False))
    coordinate_ops=tuple(p for p in potentials if getattr(p,'reflects_particles',False) or getattr(p,'moves_positions_before_force',False))
    if constraints is not None and any(getattr(p,'moves_positions_before_force',False) for p in potentials):raise ValueError('coordinate controls do not support RATTLE constraints')
    end_steps=tuple(p for p in potentials if getattr(p,'updates_velocities_at_end',False) or getattr(p,'updates_cell_at_end',False))
    cell_controls=tuple(p for p in potentials if getattr(p,'updates_cell_at_end',False))
    if len(cell_controls)>1:raise ValueError('choose one end-of-step cell control')
    if cell_controls and any(p is not None for p in (npt,integrator,constraints)):raise ValueError('cell relaxation requires ordinary integration and exclusive box control without RATTLE constraints')
    if constraints is not None and end_steps:raise ValueError('end-of-step velocity operations do not support RATTLE constraints')
    if constraints is not None and reflectors:
        raise ValueError('hard reflections do not support RATTLE constraints')
    for term in potentials:
        potential_spec(term)
    if integrator is not None:
        if not isinstance(integrator, CustomIntegrator) or thermostat is not None or npt is not None or nvt is not None:
            raise ValueError("supply a CustomIntegrator with exclusive control of time integration")
        integration_state = integrator._initial_json if _integrator_state is None else _integrator_state
        if isinstance(integrator,RegisteredIntegrator):
            integrator.validate_rows(len(x))
            try:phase=builtin_from_phase(integrator.name,json.loads(integration_state))
            except (TypeError,ValueError) as exc:raise ValueError('invalid built-in integration phase: '+str(exc)) from exc
            if phase is None:raise ValueError('unknown registered integration phase')
            phase.validate_rows(len(x))
            if phase.to_dict()!=integrator.to_dict():raise ValueError('built-in integration phase does not match its settings')
    else:
        integration_state = None
    npt_integrator = (_AxisIntegrator if axis_npt else
                      _AnisotropicIntegrator if isinstance(npt, AnisotropicNPT) else _IsotropicIntegrator)
    flexible_integrator = _StressIntegrator if isinstance(npt,StressNPT) else _TriclinicIntegrator
    ensemble = (flexible_integrator(npt,len(x),dt,_npt_rates,start_step,_chain_state,cell=cell)
                if triclinic_npt else
                npt_integrator(npt, len(x), dt, _npt_rates, start_step, _chain_state)
                if npt is not None else
                _NVTIntegrator(nvt, len(x), dt, _chain_state, start_step,
                               dof=3*len(x)-removed_dof) if nvt is not None else None)
    if _chain_state is not None and ensemble is None:
        raise ValueError("chain state requires NVT or NPT")
    measure_virial = pressure or npt is not None
    settings = RunSettings(box, mass, model, bonds, dt, angles, dihedrals,
                           tuple(name for name, _ in extra_terms), thermostat, npt,
                           integrator.name if integrator is not None else None, nvt, potentials,
                           cell if general_cell else None, constraints)
    native_terms = potentials
    native_primary = general_cell or any(getattr(term,'force_modifier',False) for term in potentials)
    if native_primary:
        native_terms = tuple(p for p in (model, bonds, angles, dihedrals) if p is not None)+potentials
    from .eam import EAM
    accelerated = [term for term in native_terms if type(term) is EAM and term.array_backend == 'numpy']
    if accelerated and len(native_terms) != 1:
        raise ValueError('NumPy EAM currently requires one independent native EAM potential')
    array_eam = None
    if accelerated:
        from .array_eam import _ArrayEAM
        array_eam = _ArrayEAM(accelerated[0], types)
    conservative = not any(getattr(term,'velocity_dependent',False) for term in native_terms) and not getattr(integrator,'dissipates_energy',False)
    measure_virial = measure_virial or not conservative
    fast_model = model is not None and not native_primary
    mass = mass.reshape(-1, 1)
    from .charge_dynamics import charge_propagator
    charge_motion=charge_propagator(native_terms)
    if charge_motion is not None and getattr(integrator,'sampling_only',False):
        raise ValueError("Monte Carlo sampling cannot include auxiliary charge dynamics")
    charge_rate=None
    if charge_velocities is not None:
        values=np.asarray(charge_velocities)
        if values.shape!=(len(x),) or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
            raise ValueError('charge velocities require one finite number per particle')
        charge_rate=np.array(values,dtype=float,copy=True)
    if charge_motion is None and charge_rate is not None:
        raise ValueError('charge velocities require their charge dynamics model')
    if charge_motion is not None and integrator is not None and not isinstance(integrator,RegisteredIntegrator):
        raise ValueError('extended charge dynamics requires ordinary nuclear integration')
    def charge_snapshot(step):
        return State(range(len(x)),np.broadcast_to(mass[:,0],(len(x),)),x,v,cell if general_cell else Cell(box),step=step,
            types=types,charges=charge,charge_velocities=charge_rate)
    def charge_arrays(snapshot):
        q,rates=np.array(snapshot.charges),np.array(snapshot.charge_velocities)
        q.flags.writeable=rates.flags.writeable=False
        return q,rates
    if charge_motion is not None:
        charge,charge_rate=charge_arrays(charge_motion.initialize(charge_snapshot(start_step)))
    if thermostat is not None:
        update_bath = _langevin_update(thermostat, mass, len(x), dt)
    if _restart_forces is not None:
        _restart_forces = np.array(_restart_forces, dtype=np.float64, copy=True)
        if (thermostat is None and conservative) or _restart_forces.shape != x.shape or not np.isfinite(_restart_forces).all():
            raise ValueError("invalid cached integration forces")


    saved_point=None
    if not conservative and _restart_forces is not None:
        virial=np.asarray(_restart_virial);lower_virial=np.asarray(_restart_virial_lower)
        if (virial.shape!=(6,) or lower_virial.shape!=(3,) or virial.dtype.kind not in 'fiu'
                or lower_virial.dtype.kind not in 'fiu' or not np.isfinite(virial).all()
                or not np.isfinite(lower_virial).all() or _restart_energy is None
                or isinstance(_restart_energy,bool) or not isfinite(_restart_energy)):
            raise ValueError('velocity-dependent point restart requires finite integration energy and virial')
        saved_point=(float(_restart_energy),np.array(virial,dtype=float,copy=True),np.array(lower_virial,dtype=float,copy=True))
    elif any(value is not None for value in (_restart_virial,_restart_virial_lower,_restart_energy)):
        raise ValueError('cached point energy and virial require velocity-dependent models and saved forces')

    def context(destination_step):
        arrays = (x, v, forces, np.broadcast_to(mass, (len(x), 1)), box)
        for array in arrays:
            array.flags.writeable = False
        return IntegrationContext(*(array.view() for array in arrays), dt, destination_step)

    def integration_array(value):
        value = np.asarray(value)
        if value.shape != x.shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
            raise ValueError("custom integrator must return finite N by 3 position and velocity arrays")
        return np.array(value, dtype=np.float64, copy=True)

    reference = None
    if fast_model:
        block_size = min(1024, (len(x) + workers - 1) // workers)
        kernel = (_MixtureKernel(model, types) if isinstance(model, LennardJonesMixture)
                  else _pair_kernel(model))
        participating = None
        if isinstance(kernel,_MixtureKernel):
            active_types = np.any(kernel.params[:,:,0] != 0,axis=1)
            if not np.all(active_types):
                participating = active_types[kernel.rows]
        elif isinstance(model,LennardJones) and model.epsilon == 0:
            participating = np.zeros(len(x),dtype=bool)
        blocks = [np.arange(i, min(i + block_size, len(x))) for i in range(0, len(x), block_size)]
        if participating is not None:
            # Keep the original block boundaries and pair accumulation order.
            blocks = [owners[participating[owners]] for owners in blocks]
        radius = model.cutoff + model.skin
        special = model.special_bonds
        special_weights = special._weights if special is not None else {}
        if special is not None:
            special._validate_ids(range(len(x)))
            if participating is not None:
                special_weights = {key:value for key,value in special_weights.items()
                                   if participating[key[0]] and participating[key[1]]}
    pool = ThreadPoolExecutor(workers) if fast_model and workers > 1 else nullcontext()
    with pool as executor:
        dispatch = executor.map if executor else map
        for step in range(steps + 1):
            previous_positions = x
            if step and charge_motion is not None:
                snapshot=charge_motion.drift(charge_motion.kick(charge_snapshot(start_step+step-1),dt/2),dt)
                charge,charge_rate=charge_arrays(snapshot)
            if step and ensemble is not None:
                x, v, box = ensemble.advance(x, v, box, forces, mass, kinetic, cell_tally, start_step + step)
                if not 0 < prod(map(float, box)) < float("inf") or not np.isfinite(x).all():
                    raise ValueError("integration produced invalid coordinates or box lengths")
                if triclinic_npt:
                    cell = ensemble.cell
                elif axis_npt and general_cell:
                    cell = Cell(tuple(map(float,box)),periodic=cell.periodic)
                widths = cell.face_heights if triclinic_npt else box
                if axis_npt and cell is not None:
                    widths = tuple(w for w,p in zip(widths,cell.periodic) if p)
                if model is not None and min(widths) < 2 * model.cutoff:
                    raise ValueError("NPT box contracted below twice the pair cutoff")
                box.flags.writeable = False
                if npt is not None:
                    settings = replace(settings, box=box,cell=cell if triclinic_npt or (axis_npt and general_cell) else settings.cell)
            elif step and integrator is not None:
                next_x, next_v, state = integrator.initial_integrate(
                    context(start_step + step), json.loads(integration_state))
                x, v = integration_array(next_x), integration_array(next_v)
                integration_state = _encode_state(state)
            elif step:
                v = v + 0.5 * dt * forces / mass
                x = x + dt * v
            if step and coordinate_ops:
                from .coordinate_steps import post_drift_arrays
                coordinate_cell=cell if general_cell else Cell(tuple(map(float,box)))
                x,v=post_drift_arrays(x,v,coordinate_cell,coordinate_ops,masses=mass,step=start_step+step)
            if step and constraints is not None:
                x,v = constraint_solver.positions(previous_positions,x,v)
            if not np.isfinite(x).all() or not np.isfinite(v).all():
                raise ValueError("integration produced nonfinite positions or velocities")
            rebuild = fast_model and (reference is None or model.skin == 0)
            if fast_model and not rebuild:
                if npt is None:
                    moved, margin = x - reference, model.skin
                else:
                    # A previously excluded pair started at least radius apart.
                    # Allow for both affine contraction and nonaffine motion.
                    dilation = box / reference_box
                    moved = x - reference*dilation
                    margin = min(dilation)*radius - model.cutoff
                if participating is not None:
                    moved = moved[participating]
                rebuild = margin <= 0 or np.any(np.einsum("ij,ij->i", moved, moved) > (margin/2)**2)
            if rebuild:
                bins = _Bins(x, box, radius,participating)
                candidates = list(dispatch(lambda owners: bins.neighbors(x, owners, radius,
                                                                         half=workers == 1), blocks))
                if special_weights:
                    candidates = [_weighted_neighbors(owners, pairs, special_weights)
                                  for owners, pairs in zip(blocks, candidates)]
                reference, reference_box = x, box
            tally = np.zeros(6) if measure_virial else None
            lower = None
            if not fast_model:
                forces, energy = np.zeros_like(x), 0.
            elif workers == 1:
                forces, energy = _half_list_forces(x, blocks, candidates, box, model, kernel, tally)
            else:
                results = dispatch(lambda args: _block_force(x, *args, box, model, kernel, measure_virial),
                                   zip(blocks, candidates))
                forces = np.empty_like(x) if participating is None else np.zeros_like(x)
                energy = 0.
                for owners, (local, contribution, block_tally) in zip(blocks, results):
                    if measure_virial:
                        tally += block_tally
                    forces[owners] = local
                    energy += contribution
            if bonds is not None and not native_primary:
                energy += _bond_forces(x, box, bonds, endpoints, forces, tally)
            if angles is not None and not native_primary:
                energy += _angle_forces(x, box, angles, triplets, forces, tally)
            if dihedrals is not None and not native_primary:
                i, j, k, l = quartets
                arms = (x[i] - x[j], x[k] - x[j], x[l] - x[k])
                for arm in arms:
                    arm -= box * np.rint(arm / box)
                torsion_energy, additions = _torsion(*(arm.T for arm in arms), dihedrals.terms,
                                                     atan=np.arctan2, cosine=np.cos,
                                                     sine=np.sin, any_true=np.any)
                if measure_virial:
                    tally += _outer_sum(arms[0], np.column_stack(additions[0]))
                    tally += _outer_sum(arms[1], np.column_stack(additions[2]))
                    tally += _outer_sum(arms[1]+arms[2], np.column_stack(additions[3]))
                energy += torsion_energy.sum()
                for rows, addition in zip(quartets, additions):
                    np.add.at(forces, rows, np.column_stack(addition))
            if native_terms:
                native_cell = cell if general_cell else Cell(box)
                if array_eam is not None:
                    result = array_eam(x, native_cell, measure_virial)
                else:
                    snapshot = State(range(len(x)), np.broadcast_to(mass[:, 0], (len(x),)), x, v,
                                     native_cell, step=start_step+step, types=types, charges=charge)
                    result = evaluate(snapshot, native_terms, virial=measure_virial)
                if array_eam is not None:
                    rebuild = array_eam.rebuilt
                if result.charges is not None:
                    charge = np.asarray(result.charges, dtype=float)
                    charge.flags.writeable = False
                forces += np.asarray(result.forces)
                energy += result.energy
                if measure_virial:
                    if result.virial_lower is not None:
                        lower = tally[3:]+np.asarray(result.virial_lower)
                    tally += np.asarray(result.virial)
            x.flags.writeable = False
            for name, potential in extra_terms:
                values = tuple(potential(x.view(), box.view()))
                if len(values) not in (2, 3):
                    raise ValueError(f"{name}: expected energy, forces, and optionally virial")
                if measure_virial:
                    if len(values) != 3:
                        raise ValueError(f"{name}: pressure requires six virial components, or nine for nonsymmetric work")
                    contribution = np.asarray(values[2])
                    if (contribution.shape not in ((6,),(9,)) or contribution.dtype.kind not in "fiu"
                            or not np.isfinite(contribution).all()):
                        raise ValueError(f"{name}: expected six finite virial components, or nine for nonsymmetric work")
                    if len(contribution) == 9:
                        lower = (tally[3:]+contribution[6:] if lower is None else lower+contribution[6:])
                    elif lower is not None:
                        lower += contribution[3:]
                    tally += contribution[:6]
                term_energy, term_forces = values[:2]
                term_forces = np.asarray(term_forces)
                if (np.ndim(term_energy) != 0 or np.asarray(term_energy).dtype.kind not in "fiu" or
                        term_forces.shape != x.shape or term_forces.dtype.kind not in "fiu"):
                    raise ValueError(f"{name}: expected a scalar energy and one force vector per particle")
                if not np.isfinite(term_forces).all() or not isfinite(term_energy):
                    raise ValueError(f"{name}: forces and potential energy must be finite")
                forces += term_forces
                energy += float(term_energy)
            restored_point=step==0 and saved_point is not None
            if restored_point:
                forces=_restart_forces;_restart_forces=None
                energy,tally,lower=saved_point;saved_point=None
            if thermostat is not None and not restored_point:
                if step == 0 and _restart_forces is not None:
                    # The saved drag used the velocity before the final half kick.
                    forces = _restart_forces
                    _restart_forces = None
                else:
                    update_bath(forces, v, start_step + step)
            if not np.isfinite(forces).all() or not isfinite(energy):
                raise ValueError("force or potential energy exceeds the finite range")
            if step==0 and isinstance(integrator,RegisteredIntegrator) and callable(getattr(integrator,'prepare_phase',None)):
                integration_state=integrator.prepare_phase(context(start_step),integration_state)
            # Cell evolution is h_dot=G*h, so upper-triangular G_ab does
            # coordinate work against W_ba. Keep the pressure observable's
            # upper tensor and the integration tensor distinct when an
            # external/noncentral force supplies the lower components.
            cell_tally = tally
            if triclinic_npt and lower is not None and not np.array_equal(lower,tally[3:]):
                cell_tally = tally.copy()
                cell_tally[3:] = lower
            if step and ensemble is not None:
                if constraints is not None:
                    # Thermostat kinetic energy must use tangent velocities,
                    # after the RATTLE velocity projection, not the unconstrained kick.
                    def project_velocity(values):
                        return constraint_solver.velocities(x,values)
                    v = ensemble.finish(v, box, forces, mass, cell_tally, project_velocity=project_velocity)
                else:
                    v = ensemble.finish(v, box, forces, mass, cell_tally)
            elif step and integrator is not None:
                next_v, state = integrator.final_integrate(
                    context(start_step + step), json.loads(integration_state))
                v = integration_array(next_v)
                integration_state = _encode_state(state)
            elif step:
                v = v + 0.5 * dt * forces / mass
            constraint_forces = None
            if step and charge_motion is not None:
                charge,charge_rate=charge_arrays(charge_motion.kick(charge_snapshot(start_step+step),dt/2,phase=1))
            if step and end_steps:
                end_cell=cell if general_cell else Cell(tuple(map(float,box)))
                for operation in end_steps:
                    if getattr(operation,'updates_cell_at_end',False):
                        moved=operation.apply(charge_snapshot(start_step+step),evaluation=Evaluation(float(energy),forces,virial=tally),dt=dt)
                        x=np.array(moved.positions,dtype=float);box=np.array(moved.cell.lengths,dtype=float);box.flags.writeable=False;cell=moved.cell;end_cell=cell
                        settings=replace(settings,box=box,cell=cell if general_cell else None)
                        continue
                    options=dict(masses=mass)
                    if getattr(operation,'requires_end_step_dt',False):options.update(dt=dt,types=types,charges=charge)
                    v=operation.apply_arrays(x,v,end_cell,start_step+step,**options)
            constraint_tally = np.zeros(6)
            if constraints is not None:
                v = constraint_solver.velocities(x,v)
                constraint_forces, constraint_tally = constraint_solver.forces(x,v,forces)
                constraint_forces.flags.writeable = False
            kinetic = 0.5 * np.sum(mass * v * v)
            if not isfinite(kinetic) or not isfinite(float(energy)+float(kinetic)):
                raise ValueError("kinetic or total energy exceeds the finite range")
            for array in (x, v, forces):
                array.flags.writeable = False
            tensor = _from_moments(tally + constraint_tally + _outer_sum(v, mass*v), box) if pressure else None
            extended = ensemble.energy(float(energy+kinetic), box) if ensemble is not None and conservative else None
            charge_kinetic=charge_motion.kinetic_energy(charge_snapshot(start_step+step)) if charge_motion is not None else 0.
            if charge_motion is not None:
                if extended is not None:extended+=charge_kinetic
                elif ensemble is None and conservative and thermostat is None:extended=float(energy+kinetic)+charge_kinetic
            if getattr(charge_motion,'dissipates_energy',False):extended=None
            if extended is not None and not isfinite(extended):
                raise ValueError("extended energy exceeds the finite range")
            yield Frame(start_step + step, x, v, forces, energy, float(kinetic), settings,
                        bool(rebuild), types, tensor, ensemble.rates if npt is not None else None,
                        integration_state, ensemble.chain_state if ensemble is not None else None,
                        extended_energy=extended, charges=charge,
                        removed_dof=removed_dof+getattr(npt or nvt or thermostat, 'extra_dof', 0),
                        constraint_forces=constraint_forces,
                        integration_virial=tuple(map(float,tally)) if lower is not None or not conservative else None,
                        integration_virial_lower=tuple(map(float,lower)) if lower is not None else
                            (tuple(map(float,tally[3:])) if not conservative else None),
                        charge_velocities=charge_rate,charge_kinetic_energy=charge_kinetic)

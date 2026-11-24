"""Single-node, threaded dynamics for particles in a periodic box."""

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import product
import json
from math import isfinite, prod

import numpy as np

from .core import particle_type
from .integrators import CustomIntegrator, IntegrationContext, _encode_state
from .nhchains import NoseHoover, _NVTIntegrator
from .npt import IsotropicNPT, _IsotropicIntegrator, _Rates
from .pressure import PressureTensor, _COMPONENTS, _from_moments
from .potentials import (FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones,
                         LennardJonesMixture, TabulatedPair, _lj_parameters, _torsion)
from .thermostat import Langevin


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


class _Bins:
    """Sorted occupied cells. Space usage is independent of empty box volume."""

    def __init__(self, positions, box, radius):
        self.box = box
        # Wider bins preserve coverage. Bound their product so a flattened
        # cell index fits in np.intp even in a very large, mostly empty box.
        max_axis = (1 << ((np.iinfo(np.intp).bits - 1) // 3)) - 1
        with np.errstate(over="ignore"):
            self.counts = np.clip(box / radius, 1, max_axis).astype(np.intp)
        self.cells = np.minimum((positions % box / box * self.counts).astype(np.intp),
                                self.counts - 1)
        keys = np.ravel_multi_index(self.cells.T, self.counts)
        self.order = keys.argsort(kind="stable")
        self.keys = keys[self.order]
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

        def table(squared, delta, weights=None):
            i = grid.searchsorted(squared, side="right") - 1
            if np.any(i < 0):
                raise ValueError("particle separation is below the first tabulated radius")
            t = (squared - grid[i]) / (grid[i+1] - grid[i])
            scale = (1-t) * scales[i] + t * scales[i+1]
            energy = (1-t) * energies[i] + t * energies[i+1]
            if weights is not None:
                scale *= weights
                energy *= weights
            delta *= scale[:, None]
            return energy.sum()

        return table

    epsilon, sigma_sq, _, shift = _lj_parameters(model.epsilon, model.sigma, model.cutoff)

    def lennard_jones(squared, delta, weights=None):
        return _lj_force(squared, delta, epsilon, sigma_sq, shift, weights)
    return lennard_jones


def _lj_force(squared, delta, epsilon, sigma_sq, shift, weights=None):
    with np.errstate(over="ignore", invalid="ignore"):
        r6 = (sigma_sq / squared)**3
        pair_energy = 4 * epsilon * r6 * (r6 - 1) - shift
        virial = 24 * epsilon * r6 * (2*r6 - 1)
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
    delta = np.take(positions, owners[row], axis=0) - np.take(positions, partner, axis=0)
    delta -= box * np.rint(delta / box)
    squared = np.einsum("ij,ij->i", delta, delta)
    if isinstance(kernel, _MixtureKernel):
        epsilon, sigma_sq, cutoff_sq, shift = kernel.parameters(owners[row], partner)
        inside = squared < cutoff_sq
    else:
        inside = squared < model.cutoff * model.cutoff
    weights = pairs[2][inside] if len(pairs) == 3 else None
    row, partner = row[inside], partner[inside]
    delta, squared = delta[inside], squared[inside]
    if tally is not None:
        displacement = delta.copy()  # The force kernel overwrites delta.
    if np.any(squared == 0):
        raise ValueError("interacting particles overlap")
    if isinstance(kernel, _MixtureKernel):
        energy = _lj_force(squared, delta, epsilon[inside], sigma_sq[inside], shift[inside], weights)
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
                thermostat: Langevin | None = None, pressure=False, npt=None, nvt=None, integrator=None):
    """Periodic dynamics with the default energy-shifted Lennard-Jones interaction."""
    model = LennardJones(skin=0.3) if model is None else model
    return periodic_md(positions, velocities, box, masses=masses, types=types, model=model, dt=dt, steps=steps,
                       workers=workers, bonds=bonds, start_step=start_step, angles=angles,
                       dihedrals=dihedrals, thermostat=thermostat, pressure=pressure, npt=npt, nvt=nvt, integrator=integrator)


def periodic_md(positions, velocities, box, *, masses=1., types=None, model=None, dt=0.002,
                steps=20, workers=1, bonds: HarmonicBonds | None = None, start_step=0,
                angles: HarmonicAngles | None = None, dihedrals: FourierDihedrals | None = None,
                extra_potentials=None, thermostat: Langevin | None = None, pressure=False, npt=None,
                integrator=None, nvt=None, _restart_forces=None, _npt_rates=None, _integrator_state=None,
                _chain_state=None):
    """Yield independent float64 snapshots, including the initial configuration.

    Coordinates are unwrapped. Mass can be a scalar or a vector. The backend
    accepts LennardJones, LennardJonesMixture, TabulatedPair, or model=None.
    Optional types are positive integer labels in particle row order.
    Each named function in extra_potentials takes read-only positions and box
    lengths and returns (total potential energy, N by 3 Cartesian forces).
    IsotropicNPT rescales all box lengths about the origin. With NPT or
    pressure=True, each callback must also return its six virial components.
    CustomIntegrator supplies fixed-cell initial/final integration hooks and
    JSON state, preserved in each frame for checkpointing.
    Close a partially consumed generator to release its worker pool immediately.
    """
    x = np.array(positions, dtype=np.float64, copy=True)
    v = np.array(velocities, dtype=np.float64, copy=True)
    box = np.array(box, dtype=np.float64, copy=True)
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
    if not np.isfinite(x).all() or not np.isfinite(v).all():
        raise ValueError("positions and velocities must be finite")
    if mass.shape not in ((), (len(x),)) or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("expected positive finite masses")
    if box.shape != (3,) or not np.isfinite(box).all() or min(box) <= 0:
        raise ValueError("expected three positive finite box lengths")
    if model is not None and min(box) < 2 * model.cutoff:
        raise ValueError("expected three finite box lengths at least twice the cutoff")
    if not isfinite(dt) or dt <= 0 or not isinstance(steps, int) or steps < 0:
        raise ValueError("expected a positive finite timestep and nonnegative integer steps")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if model is not None and model.search not in ("auto", "cell"):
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
    if npt is not None and (not isinstance(npt, IsotropicNPT) or thermostat is not None):
        raise ValueError("supply one IsotropicNPT ensemble or a Langevin thermostat")
    if nvt is not None and (not isinstance(nvt, NoseHoover) or thermostat is not None or npt is not None):
        raise ValueError("supply one NoseHoover NVT, IsotropicNPT, or Langevin thermostat")
    if npt is not None and not 0 < prod(map(float, box)) < float("inf"):
        raise ValueError("NPT requires a positive finite box volume")
    if integrator is not None:
        if not isinstance(integrator, CustomIntegrator) or thermostat is not None or npt is not None or nvt is not None:
            raise ValueError("supply a CustomIntegrator with exclusive control of time integration")
        integration_state = integrator._initial_json if _integrator_state is None else _integrator_state
    else:
        integration_state = None
    ensemble = (_IsotropicIntegrator(npt, len(x), dt, _npt_rates, start_step, _chain_state)
                if npt is not None else
                _NVTIntegrator(nvt, len(x), dt, _chain_state, start_step) if nvt is not None else None)
    if _chain_state is not None and ensemble is None:
        raise ValueError("chain state requires NVT or NPT")
    measure_virial = pressure or npt is not None
    settings = RunSettings(box, mass, model, bonds, dt, angles, dihedrals,
                           tuple(name for name, _ in extra_terms), thermostat, npt,
                           integrator.name if integrator is not None else None, nvt)
    mass = mass.reshape(-1, 1)
    if thermostat is not None:
        update_bath = _langevin_update(thermostat, mass, len(x), dt)
    if _restart_forces is not None:
        _restart_forces = np.array(_restart_forces, dtype=np.float64, copy=True)
        if thermostat is None or _restart_forces.shape != x.shape or not np.isfinite(_restart_forces).all():
            raise ValueError("invalid integration forces in Langevin checkpoint")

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
    if model is not None:
        block_size = min(1024, (len(x) + workers - 1) // workers)
        blocks = [np.arange(i, min(i + block_size, len(x))) for i in range(0, len(x), block_size)]
        kernel = (_MixtureKernel(model, types) if isinstance(model, LennardJonesMixture)
                  else _pair_kernel(model))
        radius = model.cutoff + model.skin
        special = model.special_bonds
        if special is not None:
            special._validate_ids(range(len(x)))
    pool = ThreadPoolExecutor(workers) if model is not None and workers > 1 else nullcontext()
    with pool as executor:
        dispatch = executor.map if executor else map
        for step in range(steps + 1):
            if step and ensemble is not None:
                x, v, box = ensemble.advance(x, v, box, forces, mass, kinetic, tally, start_step + step)
                if not 0 < prod(map(float, box)) < float("inf") or not np.isfinite(x).all():
                    raise ValueError("integration produced invalid coordinates or box lengths")
                if model is not None and min(box) < 2 * model.cutoff:
                    raise ValueError("NPT box contracted below twice the pair cutoff")
                box.flags.writeable = False
                if npt is not None:
                    settings = replace(settings, box=box)
            elif step and integrator is not None:
                next_x, next_v, state = integrator.initial_integrate(
                    context(start_step + step), json.loads(integration_state))
                x, v = integration_array(next_x), integration_array(next_v)
                integration_state = _encode_state(state)
            elif step:
                v = v + 0.5 * dt * forces / mass
                x = x + dt * v
            rebuild = model is not None and (reference is None or model.skin == 0)
            if model is not None and not rebuild:
                if npt is None:
                    moved, margin = x - reference, model.skin
                else:
                    # A previously excluded pair started at least radius apart.
                    # Allow for both affine contraction and nonaffine motion.
                    dilation = box / reference_box
                    moved = x - reference*dilation
                    margin = min(dilation)*radius - model.cutoff
                rebuild = margin <= 0 or np.any(np.einsum("ij,ij->i", moved, moved) > (margin/2)**2)
            if rebuild:
                bins = _Bins(x, box, radius)
                candidates = list(dispatch(lambda owners: bins.neighbors(x, owners, radius,
                                                                         half=workers == 1), blocks))
                if special is not None and special._weights:
                    candidates = [_weighted_neighbors(owners, pairs, special._weights)
                                  for owners, pairs in zip(blocks, candidates)]
                reference, reference_box = x, box
            tally = np.zeros(6) if measure_virial else None
            if model is None:
                forces, energy = np.zeros_like(x), 0.
            elif workers == 1:
                forces, energy = _half_list_forces(x, blocks, candidates, box, model, kernel, tally)
            else:
                results = dispatch(lambda args: _block_force(x, *args, box, model, kernel, measure_virial),
                                   zip(blocks, candidates))
                forces = np.empty_like(x)
                energy = 0.
                for owners, (local, contribution, block_tally) in zip(blocks, results):
                    if measure_virial:
                        tally += block_tally
                    forces[owners] = local
                    energy += contribution
            if bonds is not None:
                energy += _bond_forces(x, box, bonds, endpoints, forces, tally)
            if angles is not None:
                energy += _angle_forces(x, box, angles, triplets, forces, tally)
            if dihedrals is not None:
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
            x.flags.writeable = False
            for name, potential in extra_terms:
                values = tuple(potential(x.view(), box.view()))
                if len(values) not in (2, 3):
                    raise ValueError(f"{name}: expected energy, forces, and optionally virial")
                if measure_virial:
                    if len(values) != 3:
                        raise ValueError(f"{name}: pressure requires six virial components")
                    contribution = np.asarray(values[2])
                    if (contribution.shape != (6,) or contribution.dtype.kind not in "fiu"
                            or not np.isfinite(contribution).all()):
                        raise ValueError(f"{name}: expected six finite virial components")
                    tally += contribution
                term_energy, term_forces = values[:2]
                term_forces = np.asarray(term_forces)
                if (np.ndim(term_energy) != 0 or np.asarray(term_energy).dtype.kind not in "fiu" or
                        term_forces.shape != x.shape or term_forces.dtype.kind not in "fiu"):
                    raise ValueError(f"{name}: expected a scalar energy and one force vector per particle")
                if not np.isfinite(term_forces).all() or not isfinite(term_energy):
                    raise ValueError(f"{name}: forces and potential energy must be finite")
                forces += term_forces
                energy += float(term_energy)
            if thermostat is not None:
                if step == 0 and _restart_forces is not None:
                    # The saved drag used the velocity before the final half kick.
                    forces = _restart_forces
                    _restart_forces = None
                else:
                    update_bath(forces, v, start_step + step)
            if not np.isfinite(forces).all() or not isfinite(energy):
                raise ValueError("force or potential energy exceeds the finite range")
            if step and ensemble is not None:
                v = ensemble.finish(v, box, forces, mass, tally)
            elif step and integrator is not None:
                next_v, state = integrator.final_integrate(
                    context(start_step + step), json.loads(integration_state))
                v = integration_array(next_v)
                integration_state = _encode_state(state)
            elif step:
                v = v + 0.5 * dt * forces / mass
            kinetic = 0.5 * np.sum(mass * v * v)
            if not isfinite(kinetic):
                raise ValueError("kinetic energy exceeds the finite range")
            for array in (x, v, forces):
                array.flags.writeable = False
            tensor = _from_moments(tally + _outer_sum(v, mass*v), box) if pressure else None
            yield Frame(start_step + step, x, v, forces, energy, float(kinetic), settings,
                        bool(rebuild), types, tensor, ensemble.rates if npt is not None else None,
                        integration_state, ensemble.chain_state if ensemble is not None else None)

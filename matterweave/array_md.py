"""Single-node, threaded dynamics for periodic Lennard-Jones particles."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import product
from math import isfinite

import numpy as np

from .potentials import FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones, _torsion


@dataclass(frozen=True)
class RunSettings:
    box: np.ndarray
    masses: np.ndarray
    model: LennardJones
    bonds: HarmonicBonds | None
    dt: float
    angles: HarmonicAngles | None = None
    dihedrals: FourierDihedrals | None = None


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


class _Bins:
    """Sorted occupied cells. Space usage is independent of empty box volume."""

    def __init__(self, positions, box, radius):
        self.box = box
        self.counts = np.maximum(1, np.floor(box / radius)).astype(np.intp)
        self.cells = np.minimum((positions % box / box * self.counts).astype(np.intp),
                                self.counts - 1)
        keys = np.ravel_multi_index(self.cells.T, self.counts)
        self.order = keys.argsort(kind="stable")
        self.keys = keys[self.order]
        # Across a two-cell periodic axis the left and right neighbors coincide.
        self.offsets = tuple(product(*(range(min(3, int(n))) for n in self.counts)))

    def neighbors(self, positions, owners, radius):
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
            delta = positions[owners[active]] - positions[other]
            delta -= self.box * np.rint(delta / self.box)
            keep = (owners[active] != other) & (np.einsum("ij,ij->i", delta, delta) < radius**2)
            rows.append(active[keep])
            partners.append(other[keep])
        row, partner = np.concatenate(rows), np.concatenate(partners)
        # A fresh build on restart must accumulate each owner's forces in the
        # same order as a still-valid candidate list from an earlier step.
        order = np.lexsort((partner, row))
        return row[order], partner[order]


def _block_force(positions, owners, pairs, box, model, shift):
    row, partner = pairs
    delta = positions[owners[row]] - positions[partner]
    delta -= box * np.rint(delta / box)
    squared = np.einsum("ij,ij->i", delta, delta)
    inside = squared < model.cutoff**2
    row, delta, squared = row[inside], delta[inside], squared[inside]
    if np.any(squared == 0):
        raise ValueError("interacting particles overlap")
    r6 = (model.sigma**2 / squared)**3
    # Each block writes only its own particles. Each pair contributes twice to energy.
    energy = 0.5 * np.sum(4 * model.epsilon * r6 * (r6 - 1) - shift)
    scale = 24 * model.epsilon * r6 * (2*r6 - 1) / squared
    forces = np.column_stack([np.bincount(row, scale * delta[:, axis], minlength=len(owners))
                              for axis in range(3)])
    return forces, float(energy)


def _bond_forces(x, box, bonds, endpoints, forces):
    first, second = endpoints
    delta = x[first] - x[second]
    delta -= box * np.rint(delta / box)
    distance = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    if np.any(distance == 0):
        raise ValueError("bonded particles overlap")
    extension = distance - bonds.length
    contribution = (-bonds.stiffness * extension / distance)[:, None] * delta
    np.add.at(forces, first, contribution)
    np.add.at(forces, second, -contribution)
    return 0.5 * bonds.stiffness * np.dot(extension, extension)


def _angle_forces(x, box, angles, triplets, forces):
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
    np.add.at(forces, first, fi)
    np.add.at(forces, last, fk)
    np.add.at(forces, center, -(fi + fk))
    return 0.5 * angles.stiffness * np.dot(deviation, deviation)


def periodic_lj(positions, velocities, box, *, masses=1., model=None, dt=0.002,
                steps=20, workers=1, bonds: HarmonicBonds | None = None, start_step=0,
                angles: HarmonicAngles | None = None, dihedrals: FourierDihedrals | None = None):
    """Yield independent float64 snapshots, including the initial configuration.

    Coordinates are unwrapped. Mass can be a scalar or a vector. The backend
    uses cell bins and the model's cutoff and skin. Threads own disjoint rows.
    Close a partially consumed generator to release its worker pool immediately.
    """
    x = np.array(positions, dtype=np.float64, copy=True)
    v = np.array(velocities, dtype=np.float64, copy=True)
    box = np.array(box, dtype=np.float64, copy=True)
    mass = np.array(masses, dtype=np.float64, copy=True)
    model = LennardJones(skin=0.3) if model is None else model
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or x.shape != v.shape:
        raise ValueError("expected matching nonempty N by 3 positions and velocities")
    if not np.isfinite(x).all() or not np.isfinite(v).all():
        raise ValueError("positions and velocities must be finite")
    if mass.shape not in ((), (len(x),)) or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("expected positive finite masses")
    if box.shape != (3,) or not np.isfinite(box).all() or min(box) < 2 * model.cutoff:
        raise ValueError("expected three finite box lengths at least twice the cutoff")
    if not isfinite(dt) or dt <= 0 or not isinstance(steps, int) or steps < 0:
        raise ValueError("expected a positive finite timestep and nonnegative integer steps")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if model.search not in ("auto", "cell"):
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
    settings = RunSettings(box, mass, model, bonds, dt, angles, dihedrals)
    mass = mass.reshape(-1, 1)
    block_size = min(1024, (len(x) + workers - 1) // workers)
    blocks = [np.arange(i, min(i + block_size, len(x))) for i in range(0, len(x), block_size)]
    c6 = (model.sigma / model.cutoff)**6
    shift = 4 * model.epsilon * c6 * (c6 - 1)
    reference = None
    radius = model.cutoff + model.skin
    pool = ThreadPoolExecutor(workers) if workers > 1 else nullcontext()
    with pool as executor:
        dispatch = executor.map if executor else map
        for step in range(steps + 1):
            if step:
                v = v + 0.5 * dt * forces / mass
                x = x + dt * v
            rebuild = reference is None or model.skin == 0
            if not rebuild:
                moved = x - reference
                rebuild = np.any(np.einsum("ij,ij->i", moved, moved) > (model.skin / 2)**2)
            if rebuild:
                bins = _Bins(x, box, radius)
                candidates = list(dispatch(lambda owners: bins.neighbors(x, owners, radius), blocks))
                reference = x
            results = dispatch(lambda args: _block_force(x, *args, box, model, shift),
                               zip(blocks, candidates))
            forces = np.empty_like(x)
            energy = 0.
            for owners, (local, contribution) in zip(blocks, results):
                forces[owners] = local
                energy += contribution
            if bonds is not None:
                energy += _bond_forces(x, box, bonds, endpoints, forces)
            if angles is not None:
                energy += _angle_forces(x, box, angles, triplets, forces)
            if dihedrals is not None:
                i, j, k, l = quartets
                arms = (x[i] - x[j], x[k] - x[j], x[l] - x[k])
                for arm in arms:
                    arm -= box * np.rint(arm / box)
                torsion_energy, additions = _torsion(*(arm.T for arm in arms), dihedrals.terms,
                                                     atan=np.arctan2, cosine=np.cos,
                                                     sine=np.sin, any_true=np.any)
                energy += torsion_energy.sum()
                for rows, addition in zip(quartets, additions):
                    np.add.at(forces, rows, np.column_stack(addition))
            if step:
                v = v + 0.5 * dt * forces / mass
            kinetic = 0.5 * np.sum(mass * v * v)
            for array in (x, v, forces):
                array.flags.writeable = False
            yield Frame(start_step + step, x, v, forces, energy, float(kinetic), settings, bool(rebuild))

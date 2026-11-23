"""Versioned checkpoints for the periodic NumPy integrator."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .array_md import Frame, periodic_lj
from .potentials import FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones


def save_checkpoint(path, frame: Frame):
    """Atomically replace path with a completed frame, preserving full precision."""
    settings = frame.settings
    if settings is None:
        raise ValueError("frame has no simulation settings")
    model = settings.model
    bonds = settings.bonds
    metadata = {
        "version": 1 if settings.angles is None else 2,
        "step": frame.step,
        "dt": float(settings.dt),
        "model": {"epsilon": float(model.epsilon), "sigma": float(model.sigma),
                  "cutoff": float(model.cutoff), "skin": float(model.skin), "search": model.search},
        "bonds": None if bonds is None else {"stiffness": float(bonds.stiffness),
                                             "length": float(bonds.length)},
    }
    extra_arrays = {}
    if settings.dihedrals is not None:
        metadata["version"] = 3
        metadata["terms"] = settings.dihedrals.terms
        metadata["angles"] = None
        extra_arrays["dihedrals"] = np.asarray(settings.dihedrals.dihedrals, dtype=np.int64).reshape(-1, 4)
    if settings.angles is not None:
        angles = settings.angles
        metadata["angles"] = {"stiffness": float(angles.stiffness), "theta0": float(angles.theta0)}
        extra_arrays["triplets"] = np.asarray(angles.angles, dtype=np.int64).reshape(-1, 3)
    path = Path(path)
    temp = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    try:
        with temp:
            np.savez(temp, metadata=json.dumps(metadata), positions=frame.positions,
                     velocities=frame.velocities, box=settings.box, masses=settings.masses,
                     endpoints=np.asarray(bonds.bonds if bonds else (), dtype=np.intp).reshape(-1, 2),
                     **extra_arrays)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def restart(path, *, steps, workers=1):
    """Yield the saved frame, then advance by the requested number of steps."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata.get("version") not in (1, 2, 3):
            raise ValueError("unsupported MatterWeave checkpoint version")
        model = LennardJones(**metadata["model"])
        bonds = None
        if metadata["bonds"] is not None:
            bonds = HarmonicBonds(archive["endpoints"].tolist(), **metadata["bonds"])
        angles = None
        if metadata["version"] == 2 or (metadata["version"] == 3 and metadata["angles"] is not None):
            angles = HarmonicAngles(archive["triplets"].tolist(), **metadata["angles"])
        dihedrals = None
        if metadata["version"] == 3:
            dihedrals = FourierDihedrals(archive["dihedrals"].tolist(), metadata["terms"])
        frames = periodic_lj(archive["positions"], archive["velocities"], archive["box"],
                             masses=archive["masses"], model=model, bonds=bonds, angles=angles,
                             dihedrals=dihedrals, dt=metadata["dt"], start_step=metadata["step"],
                             steps=steps, workers=workers)
    return frames

"""Versioned checkpoints for the periodic NumPy integrator."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .nhchains import NoseHoover
from .npt import IsotropicNPT
from .integrators import CustomIntegrator, _encode_state
from .array_md import Frame, periodic_md
from .potentials import (FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones,
                         LennardJonesMixture, TabulatedPair)
from .special_bonds import SpecialBonds
from .thermostat import Langevin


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
    typed = isinstance(model, LennardJonesMixture) or (frame.types is not None and np.any(frame.types != 1))
    special = model.special_bonds if model is not None else None
    if isinstance(model, LennardJones):
        metadata["model"] = dict(epsilon=float(model.epsilon), sigma=float(model.sigma),
                                 cutoff=float(model.cutoff), skin=float(model.skin), search=model.search)
        if (typed or special is not None or settings.extra_potential_names or
                settings.thermostat is not None or settings.npt is not None or
                settings.integrator_name is not None or settings.nvt is not None or frame.protocol_state is not None):
            metadata.update(version=4)
            metadata["model"]["style"] = "lennard_jones"
    else:
        metadata.update(version=4, model=None)
        if isinstance(model, LennardJonesMixture):
            metadata["model"] = dict(style="lennard_jones_mixture", coefficients=model.coefficients,
                                     mix=model.mix, skin=float(model.skin), search=model.search)
        elif model is not None:
            metadata["model"] = dict(style="tabulated", skin=float(model.skin), search=model.search)
            for name in ("radii", "energies", "forces"):
                extra_arrays["table_" + name] = np.asarray(getattr(model, name), dtype=np.float64)
    if metadata["version"] == 4:
        metadata.setdefault("angles", None)
        metadata.setdefault("terms", None)
        metadata["extra_potentials"] = settings.extra_potential_names
    if settings.thermostat is not None:
        metadata.update(version=5, langevin=asdict(settings.thermostat))
        extra_arrays["integration_forces"] = frame.forces
    if (typed or special is not None or settings.npt is not None or settings.nvt is not None or
            settings.integrator_name is not None or frame.protocol_state is not None):
        metadata["version"] = 6
        metadata.setdefault("langevin", None)
        extra_arrays["types"] = frame.types
    if special is not None:
        metadata.update(version=7, special_lj=special.lj)
        extra_arrays["special_bonds"] = np.asarray(special.bonds, dtype=np.int64).reshape(-1, 2)
    if settings.npt is not None:
        metadata.update(version=8, npt=asdict(settings.npt), npt_rates=frame.npt_rates)
    if settings.integrator_name is not None:
        metadata.update(version=9, integrator_name=settings.integrator_name,
                        integrator_state=json.loads(frame.integrator_state))
    if settings.nvt is not None or frame.chain_state is not None:
        metadata.update(version=10, nvt=asdict(settings.nvt) if settings.nvt else None,
                        chain_state=json.loads(frame.chain_state))
    if frame.protocol_state is not None:
        metadata.update(version=11, protocol=json.loads(frame.protocol_state))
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


def restart(path, *, steps, workers=1, extra_potentials=None, pressure=False, integrator=None,
            _single_stage=False, _start_step=None):
    """Yield the saved frame, then advance by the requested number of steps."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        version = metadata.get("version")
        if version not in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
            raise ValueError("unsupported MatterWeave checkpoint version")
        if "protocol" in metadata and not _single_stage:
            from .protocol import restart_protocol
            if integrator is not None or extra_potentials:
                raise ValueError("protocol checkpoints use run-file interactions")
            return restart_protocol(path, steps=steps, workers=workers, pressure=pressure)
        integration_state = None
        if "integrator_name" in metadata:
            name = metadata["integrator_name"]
            if not isinstance(integrator, CustomIntegrator) or integrator.name != name:
                raise ValueError(f"checkpoint requires custom integrator {name!r}")
            integration_state = _encode_state(metadata["integrator_state"])
        elif integrator is not None:
            raise ValueError("checkpoint does not use a custom integrator")
        names = metadata["extra_potentials"] if version >= 4 else ()
        supplied = {} if extra_potentials is None else extra_potentials
        if set(names) != set(supplied):
            raise ValueError(f"checkpoint requires extra potential names {list(names)}")
        extra_terms = {name: supplied[name] for name in names}
        if version < 4:
            model = LennardJones(**metadata["model"])
        elif metadata["model"] is None:
            model = None
        else:
            params = dict(metadata["model"])
            style = params.pop("style")
            if version == 7 or (version >= 8 and "special_lj" in metadata):
                params["special_bonds"] = SpecialBonds(archive["special_bonds"], metadata["special_lj"])
            if style == "lennard_jones":
                model = LennardJones(**params)
            elif style == "lennard_jones_mixture" and version >= 6:
                model = LennardJonesMixture(**params)
            elif style == "tabulated":
                model = TabulatedPair(archive["table_radii"], archive["table_energies"],
                                      archive["table_forces"], **params)
            else:
                raise ValueError("unknown pair model in checkpoint")
        bonds = None
        if metadata["bonds"] is not None:
            bonds = HarmonicBonds(archive["endpoints"].tolist(), **metadata["bonds"])
        angles = None
        if version >= 2 and metadata["angles"] is not None:
            angles = HarmonicAngles(archive["triplets"].tolist(), **metadata["angles"])
        dihedrals = None
        if version >= 3 and metadata["terms"] is not None:
            dihedrals = FourierDihedrals(archive["dihedrals"].tolist(), metadata["terms"])
        thermostat = (Langevin(**metadata["langevin"]) if version >= 5 and
                      metadata["langevin"] is not None else None)
        npt = IsotropicNPT(**metadata["npt"]) if "npt" in metadata else None
        rates = metadata.get("npt_rates")
        if npt is not None and not isinstance(rates, list):
            raise ValueError("expected NPT rates in checkpoint")
        frames = periodic_md(archive["positions"], archive["velocities"], archive["box"],
                             masses=archive["masses"], model=model, bonds=bonds, angles=angles,
                             dihedrals=dihedrals, dt=metadata["dt"],
                             start_step=metadata["step"] if _start_step is None else _start_step,
                             steps=steps, workers=workers, extra_potentials=extra_terms, pressure=pressure,
                             npt=npt, _npt_rates=rates, integrator=integrator,
                             nvt=NoseHoover(**metadata["nvt"]) if metadata.get("nvt") else None,
                             _chain_state=json.dumps(metadata["chain_state"]) if "chain_state" in metadata else None,
                             _integrator_state=integration_state,
                             types=archive["types"] if version >= 6 else None, thermostat=thermostat,
                             _restart_forces=archive["integration_forces"] if thermostat is not None else None)
    return frames

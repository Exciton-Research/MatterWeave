"""Versioned checkpoints for the periodic NumPy integrator."""

import json
import os
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from .nhchains import NoseHoover
from .npt import AxisNPT,AnisotropicNPT, IsotropicNPT, StressNPT, TriclinicNPT, npt_from_spec
from .integrators import CustomIntegrator, _encode_state
from .array_md import Frame, periodic_md
from .potentials import (FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones,
                         LennardJonesMixture, TabulatedPair)
from .special_bonds import SpecialBonds,DrudeSpecialBonds
from .thermostat import Langevin
from .drude_thermostat import DrudeLangevin


def save_checkpoint(path, frame: Frame):
    """Atomically replace path with a completed frame, preserving full precision."""
    settings = frame.settings
    if settings is None:
        raise ValueError("frame has no simulation settings")
    _validate_frame(frame)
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
        if isinstance(special,DrudeSpecialBonds):
            metadata['drude_pairs'] = special.pairs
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
    if frame.chain_state is not None:
        metadata["version"] = 13
    if model is not None and (getattr(model, "cutoff_mode", "energy_shift") != "energy_shift" or
                              getattr(model, "interpolation", "linear") != "linear"):
        metadata["version"] = max(metadata["version"], 12)
        metadata.setdefault("angles", None)
        metadata.setdefault("terms", None)
        metadata.setdefault("extra_potentials", settings.extra_potential_names)
        metadata.setdefault("langevin", None)
        extra_arrays["types"] = frame.types
        if isinstance(model, TabulatedPair):
            metadata["model"]["interpolation"] = model.interpolation
        else:
            metadata["model"].update(style="lennard_jones_mixture" if isinstance(model, LennardJonesMixture)
                                     else "lennard_jones", cutoff_mode=model.cutoff_mode)
    if (settings.potentials or settings.cell is not None or settings.constraints is not None
            or isinstance(settings.npt, AnisotropicNPT) or frame.radii is not None or frame.semiaxes is not None
            or (frame.charges is not None and np.any(frame.charges))):
        from .native import potential_spec
        metadata['version'] = 14
        metadata.setdefault('angles', None)
        metadata.setdefault('terms', None)
        metadata.setdefault('extra_potentials', settings.extra_potential_names)
        metadata.setdefault('langevin', None)
        if isinstance(model, LennardJones):
            metadata['model']['style'] = 'lennard_jones'
        metadata['potentials'] = [potential_spec(p) for p in settings.potentials]
        metadata['cell'] = None if settings.cell is None else dict(lengths=settings.cell.lengths,
            tilts=settings.cell.tilts, periodic=settings.cell.periodic)
        extra_arrays['charges'] = frame.charges if frame.charges is not None else np.zeros(len(frame.positions))
        extra_arrays['types'] = frame.types
    if settings.constraints is not None:
        metadata['version'] = 15
        metadata['constraints'] = asdict(settings.constraints)
    if isinstance(settings.npt, AnisotropicNPT):
        metadata['version'] = 16
        metadata['npt']['mode'] = 'aniso'
    if isinstance(settings.npt,AxisNPT):
        metadata['npt']['mode'] = 'axes'
    if frame.radii is not None:
        metadata['version'] = 17
        metadata['sphere_energy'] = float(frame.potential_energy)
        for name in ('radii','angular_velocities','torques'):
            extra_arrays[name] = getattr(frame,name)
        extra_arrays['integration_forces'] = frame.forces
        extra_arrays['integration_virial'] = np.asarray(frame.integration_virial)
        if frame.integration_virial_lower is not None:
            extra_arrays['integration_virial_lower'] = np.asarray(frame.integration_virial_lower)
        if any(getattr(p,'history',False) for p in settings.potentials):
            metadata['version'] = 18
            metadata['contact_history'] = frame.contact_history
        if settings.nvt is not None or settings.thermostat is not None:
            metadata.update(version=24,particle_kind='sphere',contact_history=frame.contact_history)
    if isinstance(settings.npt,TriclinicNPT):
        metadata['version'] = 19
        metadata['npt']['mode'] = 'tri'
    if isinstance(settings.npt,StressNPT):
        metadata['version'] = 20
        metadata['npt']['mode'] = 'stress'
    if frame.radii is not None and settings.npt is not None:
        metadata.update(version=25,particle_kind='sphere',contact_history=frame.contact_history)
    if frame.semiaxes is not None:
        metadata.update(version=23 if settings.thermostat is not None else 22 if settings.npt is not None else 21,
                        particle_kind='ellipsoid',ellipsoid_energy=float(frame.potential_energy))
        for name in ('semiaxes','quaternions','angular_momenta','torques'):
            extra_arrays[name] = getattr(frame,name)
        extra_arrays['integration_forces'] = frame.forces
        extra_arrays['integration_virial'] = np.asarray(frame.integration_virial)
        if frame.integration_virial_lower is not None:
            extra_arrays['integration_virial_lower'] = np.asarray(frame.integration_virial_lower)
    if model is not None and model.special_bonds is not None and model.special_bonds.coul != (1.,1.,1.):
        metadata['special_coul'] = model.special_bonds.coul
    if frame.charge_velocities is not None:
        metadata.update(charge_dynamics_base_version=metadata['version'],version=26,
            charge_kinetic_energy=float(frame.charge_kinetic_energy))
        extra_arrays['charge_velocities']=frame.charge_velocities
    if (frame.radii is None and frame.semiaxes is None and
            any(getattr(p,'velocity_dependent',False) for p in settings.potentials)):
        metadata.update(velocity_forces_base_version=metadata['version'],version=27,
            point_energy=float(frame.potential_energy))
        extra_arrays['integration_forces']=frame.forces
        extra_arrays['integration_virial']=np.asarray(frame.integration_virial)
        extra_arrays['integration_virial_lower']=np.asarray(frame.integration_virial_lower)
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


def _metadata(archive):
    from .runfile import _unique_fields
    metadata = json.loads(archive["metadata"].item(), object_pairs_hook=_unique_fields)
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata must be an object")
    version = metadata.get("version")
    if type(version) is int and version==27:
        base=metadata.get('velocity_forces_base_version');energy=metadata.get('point_energy')
        if (type(base) is not int or not 14<=base<=26 or type(energy) not in (int,float)
                or not isfinite(energy) or any(name not in archive for name in
                    ('integration_forces','integration_virial','integration_virial_lower'))):
            raise ValueError('velocity-dependent point checkpoint requires its base format and integration state')
        metadata=dict(metadata,version=base);version=base
    elif 'velocity_forces_base_version' in metadata or 'point_energy' in metadata:
        raise ValueError('velocity-dependent point state requires checkpoint version 27')
    if type(version) is int and version==26:
        base=metadata.get('charge_dynamics_base_version')
        if type(base) is not int or not 14<=base<=25 or 'charge_velocities' not in archive:
            raise ValueError('extended charge checkpoint requires its base format and charge velocities')
        kinetic=metadata.get('charge_kinetic_energy')
        if type(kinetic) not in (int,float) or not isfinite(kinetic) or kinetic<0:
            raise ValueError('extended charge checkpoint requires finite charge kinetic energy')
        metadata=dict(metadata,version=base)
        version=base
    elif ('charge_dynamics_base_version' in metadata or 'charge_kinetic_energy' in metadata or
            'charge_velocities' in archive):
        raise ValueError('charge phase state requires checkpoint version 26')
    if type(version) is not int or not 1 <= version <= 25:
        raise ValueError("unsupported MatterWeave checkpoint version")
    if version in (21,22,23) and metadata.get('particle_kind') != 'ellipsoid':
        raise ValueError('version 21/22/23 checkpoint requires ellipsoid particle state')
    if version in (24,25) and metadata.get('particle_kind') != 'sphere':
        raise ValueError('version 24/25 checkpoint requires sphere particle state')
    if version not in (21,22,23,24,25) and 'particle_kind' in metadata:
        raise ValueError('finite-particle state marker requires checkpoint version 21-25')
    if version == 21 and metadata.get('npt') is not None:
        raise ValueError('ellipsoid NPT requires checkpoint version 22')
    if version == 22 and metadata.get('npt') is None:
        raise ValueError('version 22 checkpoint requires ellipsoid NPT')
    if version in (21,22) and metadata.get('langevin') is not None:
        raise ValueError('ellipsoid Langevin requires checkpoint version 23')
    if version == 23 and (metadata.get('langevin') is None or metadata.get('npt') is not None
                         or metadata.get('nvt') is not None):
        raise ValueError('version 23 checkpoint requires exclusive ellipsoid Langevin control')
    if version in (17,18) and any(metadata.get(name) is not None for name in ('nvt','langevin','npt')):
        raise ValueError('thermostatted spheres require checkpoint version 24')
    if version == 24:
        if (metadata.get('npt') is not None or
                sum(metadata.get(name) is not None for name in ('nvt','langevin')) != 1):
            raise ValueError('version 24 checkpoint requires exclusive sphere NVT or Langevin control')
        if metadata.get('nvt') is not None and 'chain_state' not in metadata:
            raise ValueError('sphere NVT checkpoint requires its thermostat state')
    if version == 25:
        if metadata.get('npt') is None or any(metadata.get(name) is not None for name in ('nvt','langevin')):
            raise ValueError('version 25 checkpoint requires exclusive sphere NPT control')
        if 'chain_state' not in metadata:
            raise ValueError('sphere NPT checkpoint requires its thermostat and reference state')
    if version in (24,25):
        if not isinstance(metadata.get('contact_history'),list):
            raise ValueError('thermostatted sphere checkpoint requires its contact history')
    if type(metadata.get("step")) is not int or metadata["step"] < 0:
        raise ValueError("checkpoint step must be a nonnegative integer")
    if type(metadata.get("dt")) not in (int, float) or not isfinite(metadata["dt"]) or metadata["dt"] <= 0:
        raise ValueError("checkpoint timestep must be positive and finite")
    for name in ("model", "bonds", "angles", "langevin", "npt", "nvt", "protocol", "cell", "constraints"):
        if name in metadata and metadata[name] is not None and not isinstance(metadata[name], dict):
            raise ValueError(f"checkpoint {name} must be an object")
    names = metadata.get("extra_potentials", [])
    if (not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("checkpoint extra potential names must be distinct strings")
    return metadata


def _validate_frame(frame):
    settings = frame.settings
    n = len(frame.positions)
    from .charge_dynamics import charge_propagator
    motion=charge_propagator(frame.settings.potentials)
    if (motion is None)!=(frame.charge_velocities is None):
        raise ValueError('charge phase state requires its original charge dynamics model')
    if motion is not None:
        rates=np.asarray(frame.charge_velocities)
        if rates.shape!=(n,) or rates.dtype.kind not in 'fiu' or not np.isfinite(rates).all():
            raise ValueError('charge checkpoint velocities require one finite number per particle')
        from .induced_dipoles import _state
        snapshot=_state(frame);initial=motion.initialize(snapshot)
        if initial.charges!=snapshot.charges or initial.charge_velocities!=snapshot.charge_velocities:
            raise ValueError('charge phase state must satisfy its charge and velocity constraints')
        expected=motion.kinetic_energy(snapshot)
        if not isfinite(frame.charge_kinetic_energy) or frame.charge_kinetic_energy!=expected:
            raise ValueError('charge kinetic energy must match its saved velocities and fictitious masses')
    elif frame.charge_kinetic_energy!=0.:
        raise ValueError('charge kinetic energy requires charge phase state')
    if type(frame.step) is not int or frame.step < 0 or n == 0:
        raise ValueError("checkpoint needs a completed nonnegative step and particles")
    for name in ("positions", "velocities", "forces"):
        values = np.asarray(getattr(frame, name))
        if values.shape != (n, 3) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"checkpoint {name} must contain finite Cartesian vectors")
    if (not all(isfinite(e) for e in (frame.potential_energy, frame.kinetic_energy))
            or not isfinite(frame.potential_energy+frame.kinetic_energy)):
        raise ValueError("checkpoint energies must be finite")
    if (frame.radii is None and frame.semiaxes is None and
            any(getattr(p,'velocity_dependent',False) for p in frame.settings.potentials)):
        for name,width in (('integration_virial',6),('integration_virial_lower',3)):
            values=np.asarray(getattr(frame,name))
            if values.shape!=(width,) or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
                raise ValueError('velocity-dependent point checkpoint requires its finite integration virial')
    box, mass = np.asarray(frame.settings.box), np.asarray(frame.settings.masses)
    if not isfinite(frame.settings.dt) or frame.settings.dt <= 0:
        raise ValueError("checkpoint timestep must be positive and finite")
    if frame.extended_energy is not None and not isfinite(frame.extended_energy):
        raise ValueError("checkpoint extended energy must be finite")
    if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
        raise ValueError("checkpoint box lengths must be positive and finite")
    if frame.settings.cell is not None and not np.array_equal(box,frame.settings.cell.lengths):
        raise ValueError('checkpoint cell lengths must match the box')
    if isinstance(frame.settings.npt,TriclinicNPT) and frame.settings.cell is None:
        raise ValueError('triclinic NPT checkpoint requires the complete cell')
    if isinstance(frame.settings.npt,AxisNPT):
        from .core import Cell
        from .npt import _AxisIntegrator
        frame.settings.npt.validate_cell(frame.settings.cell or Cell(box))
        _AxisIntegrator(frame.settings.npt,n,frame.settings.dt,frame.npt_rates,frame.step,frame.chain_state)
    if isinstance(frame.settings.npt,StressNPT) and frame.semiaxes is None and frame.radii is None:
        from .npt import _StressIntegrator
        if frame.chain_state is None:
            raise ValueError('stress NPT checkpoint requires its reference cell state')
        _StressIntegrator(frame.settings.npt,n,frame.settings.dt,frame.npt_rates,frame.step,
                          frame.chain_state,cell=frame.settings.cell)
    if mass.shape not in ((), (n,)) or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("checkpoint masses must be positive and finite")
    if frame.types is not None:
        labels = np.asarray(frame.types)
        if (labels.shape != (n,) or labels.dtype.kind not in 'iu' or np.any(labels <= 0)
                or int(labels.max()) >= 2**63):
            raise ValueError("checkpoint needs one positive signed 64-bit type per particle")
    if frame.charges is not None:
        charges = np.asarray(frame.charges)
        if charges.shape != (n,) or charges.dtype.kind not in 'fiu' or not np.isfinite(charges).all():
            raise ValueError('checkpoint charges must be finite with one entry per particle')
    builtin=None
    if frame.settings.integrator_name is not None:
        from .registered_integrators import builtin_from_phase
        try:builtin=builtin_from_phase(frame.settings.integrator_name,json.loads(frame.integrator_state))
        except (TypeError,ValueError) as exc:raise ValueError('invalid built-in integration phase: '+str(exc)) from exc
        if builtin is not None:builtin.validate_rows(n)
    constraint_count = 0
    if frame.settings.constraints is not None:
        from .constraints import Rattle
        if not isinstance(frame.settings.constraints,Rattle) or frame.settings.npt is not None:
            raise ValueError('constraint checkpoints require Rattle and a fixed cell')
        frame.settings.constraints.rows(range(n))
        constraint_count = len(frame.settings.constraints.bonds)
        if frame.removed_dof != constraint_count+getattr(settings.npt or settings.nvt or settings.thermostat, 'extra_dof', 0):
            raise ValueError('checkpoint removed degrees of freedom do not match its constraints')
    if frame.radii is not None:
        if frame.settings.integrator_name is not None:
            raise ValueError('sphere checkpoints require native dynamics')
        if frame.settings.npt is not None:
            from .core import State
            from .finite_npt import _FiniteParticleNPT
            if (frame.settings.nvt is not None or frame.settings.thermostat is not None or
                    frame.chain_state is None or frame.npt_rates is None):
                raise ValueError('sphere NPT checkpoint requires exclusive NPT and its ensemble state')
            if frame.settings.cell is None or frame.integration_virial_lower is None:
                raise ValueError('sphere NPT checkpoint requires the complete cell and lower shear virial')
            state = State(range(n),np.broadcast_to(mass,(n,)),frame.positions,frame.velocities,
                frame.settings.cell,step=frame.step,radii=frame.radii,angular_velocities=frame.angular_velocities)
            _FiniteParticleNPT(frame.settings.npt,state,frame.settings.dt,frame.npt_rates,frame.chain_state)
        if frame.settings.nvt is not None:
            from .nhchains import _NVTIntegrator
            if frame.settings.thermostat is not None or frame.chain_state is None:
                raise ValueError('sphere NVT checkpoint requires exclusive NVT and its thermostat state')
            _NVTIntegrator(frame.settings.nvt,n,frame.settings.dt,frame.chain_state,frame.step,dof=6*n-constraint_count)
        elif frame.chain_state is not None and frame.settings.npt is None:
            raise ValueError('sphere thermostat chain state requires NVT')
        if frame.settings.thermostat is not None and (not isinstance(frame.settings.thermostat,Langevin)
                or frame.settings.thermostat.angmom is not None):
            raise ValueError('sphere Langevin checkpoints require sphere thermostat settings')
        radii = np.asarray(frame.radii)
        if radii.shape != (n,) or radii.dtype.kind not in 'fiu' or not np.isfinite(radii).all() or np.any(radii <= 0):
            raise ValueError('checkpoint sphere radii must be finite and positive')
        for name in ('angular_velocities','torques'):
            values = np.asarray(getattr(frame,name))
            if values.shape != (n,3) or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
                raise ValueError(f'checkpoint {name} must be finite with one vector per sphere')
        if (not isfinite(frame.rotational_kinetic_energy) or frame.rotational_kinetic_energy < 0
                or frame.integration_virial is None or len(frame.integration_virial) != 6
                or not all(map(isfinite,frame.integration_virial))):
            raise ValueError('checkpoint sphere kinetic energy or integration virial is invalid')
        from .core import State,_history_models
        snapshot = State(range(n),np.broadcast_to(mass,(n,)),frame.positions,frame.velocities,
                         radii=frame.radii,angular_velocities=frame.angular_velocities,contact_history=frame.contact_history)
        _history_models(snapshot,frame.settings.potentials)
        if frame.integration_virial_lower is not None:
            values = np.asarray(frame.integration_virial_lower)
            if values.shape != (3,) or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
                raise ValueError('checkpoint lower shear virial requires three finite components')
    if frame.semiaxes is not None:
        from .core import State
        if (frame.radii is not None or frame.contact_history or (frame.settings.integrator_name is not None and not getattr(builtin,'integrates_bodies',False))):
            raise ValueError('ellipsoid checkpoints require native dynamics')
        if getattr(builtin,'integrates_bodies',False) and any(value is not None for value in (frame.settings.nvt,frame.settings.npt,frame.settings.thermostat,frame.settings.constraints,frame.chain_state,frame.npt_rates)):
            raise ValueError('Brownian body checkpoints require exclusive fixed-cell integration')
        if frame.settings.thermostat is not None and (not isinstance(frame.settings.thermostat,Langevin)
                or frame.settings.nvt is not None or frame.settings.npt is not None or frame.chain_state is not None):
            raise ValueError('ellipsoid Langevin checkpoints require exclusive thermostat control')
        if frame.settings.npt is not None:
            from .asphere_npt import _EllipsoidNPT
            if frame.settings.nvt is not None or frame.chain_state is None or frame.npt_rates is None:
                raise ValueError('ellipsoid NPT checkpoint requires exclusive NPT and its ensemble state')
            if frame.settings.cell is None or frame.integration_virial_lower is None:
                raise ValueError('ellipsoid NPT checkpoint requires the complete cell and lower shear virial')
            state = State(range(n),np.broadcast_to(mass,(n,)),frame.positions,frame.velocities,
                frame.settings.cell,step=frame.step,semiaxes=frame.semiaxes,
                quaternions=frame.quaternions,angular_momenta=frame.angular_momenta)
            _EllipsoidNPT(frame.settings.npt,state,frame.settings.dt,frame.npt_rates,frame.chain_state)
        if frame.settings.nvt is not None:
            from .nhchains import _NVTIntegrator
            if frame.chain_state is None:
                raise ValueError('ellipsoid NVT checkpoint requires its thermostat state')
            from .core import _rotational_dof
            _NVTIntegrator(frame.settings.nvt,n,frame.settings.dt,frame.chain_state,frame.step,dof=3*n+_rotational_dof(frame)-constraint_count)
        for name,width in (('semiaxes',3),('quaternions',4),('angular_momenta',3),('torques',3)):
            values = np.asarray(getattr(frame,name))
            if values.shape != (n,width) or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
                raise ValueError(f'checkpoint {name} requires one finite vector per ellipsoid')
        snapshot = State(range(n),np.broadcast_to(mass,(n,)),frame.positions,frame.velocities,
            semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta)
        if not np.array_equal(frame.quaternions,snapshot.quaternions):
            raise ValueError('checkpoint ellipsoid quaternions must already be normalized')
        if (not isfinite(frame.rotational_kinetic_energy) or frame.rotational_kinetic_energy < 0
                or frame.integration_virial is None or len(frame.integration_virial) != 6
                or not all(map(isfinite,frame.integration_virial))):
            raise ValueError('checkpoint ellipsoid rotation energy or integration virial is invalid')
        if frame.integration_virial_lower is not None:
            values = np.asarray(frame.integration_virial_lower)
            if values.shape != (3,) or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
                raise ValueError('checkpoint lower shear virial requires three finite components')


def restart(path, *, steps, workers=1, extra_potentials=None, pressure=False, integrator=None,
            _single_stage=False, _start_step=None):
    """Read a checkpoint, reporting malformed contents as a ValueError."""
    try:
        return _restart(path, steps=steps, workers=workers, extra_potentials=extra_potentials,
                        pressure=pressure, integrator=integrator, _single_stage=_single_stage,
                        _start_step=_start_step)
    except (KeyError, TypeError, AttributeError, IndexError, EOFError, BadZipFile, OverflowError) as exc:
        raise ValueError(f"invalid MatterWeave checkpoint: {exc}") from exc


def _restart(path, *, steps, workers=1, extra_potentials=None, pressure=False, integrator=None,
            _single_stage=False, _start_step=None):
    """Yield the saved frame, then advance by the requested number of steps."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = _metadata(archive)
        version = metadata["version"]
        if "protocol" in metadata and not _single_stage:
            from .protocol import restart_protocol
            if integrator is not None or extra_potentials:
                raise ValueError("protocol checkpoints use run-file interactions")
            return restart_protocol(path, steps=steps, workers=workers, pressure=pressure)
        integration_state = None
        if "integrator_name" in metadata:
            name = metadata["integrator_name"]
            from .registered_integrators import RegisteredIntegrator,builtin_from_phase
            builtin=builtin_from_phase(name,metadata["integrator_state"])
            if builtin is not None:
                builtin.validate_rows(len(archive['positions']))
                if integrator is None:integrator=builtin
                elif not isinstance(integrator,RegisteredIntegrator) or integrator.to_dict()!=builtin.to_dict():raise ValueError('checkpoint built-in integrator settings do not match')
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
                arguments = (archive["special_bonds"],metadata["special_lj"],metadata.get('special_coul',(1.,1.,1.)))
                params['special_bonds'] = (DrudeSpecialBonds(*arguments,pairs=metadata['drude_pairs'])
                    if 'drude_pairs' in metadata else SpecialBonds(*arguments))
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
        bath_spec = metadata.get('langevin') if version >= 5 else None
        thermostat = ((DrudeLangevin if 'pairs' in bath_spec else Langevin)(**bath_spec)
                      if bath_spec is not None else None)
        npt = npt_from_spec(metadata["npt"]) if "npt" in metadata else None
        if isinstance(npt,StressNPT) and (version < 20 or 'chain_state' not in metadata):
            raise ValueError('stress NPT requires checkpoint version 20 and its reference cell state')
        if isinstance(npt,TriclinicNPT) and version < 19:
            raise ValueError('triclinic NPT requires checkpoint version 19')
        if isinstance(npt, AnisotropicNPT) and version < 16:
            raise ValueError('anisotropic NPT requires checkpoint version 16')
        rates = metadata.get("npt_rates")
        if npt is not None and not isinstance(rates, list):
            raise ValueError("expected NPT rates in checkpoint")
        from .core import Cell
        from .native import potential_from_spec
        from .constraints import Rattle
        cell = Cell(**metadata['cell']) if metadata.get('cell') is not None else archive['box']
        if isinstance(npt,TriclinicNPT) and (not isinstance(cell,Cell)
                or not np.array_equal(archive['box'],cell.lengths)):
            raise ValueError('triclinic NPT checkpoint requires a matching complete cell')
        terms = metadata.get('potentials', [])
        if not isinstance(terms, list):
            raise ValueError('checkpoint potentials must be a list')
        native_models=tuple(potential_from_spec(p) for p in terms)
        from .charge_dynamics import charge_propagator
        motion=charge_propagator(native_models)
        has_phase='charge_dynamics_base_version' in metadata
        if (motion is not None)!=has_phase:
            raise ValueError('charge phase checkpoint requires its original charge dynamics model')
        charge_velocity=archive['charge_velocities'] if has_phase else None
        if has_phase:
            if (charge_velocity.shape!=(len(archive['positions']),) or charge_velocity.dtype.kind not in 'fiu' or
                    not np.isfinite(charge_velocity).all()):
                raise ValueError('saved charge velocities require one finite number per particle')
            from .core import State
            phase_cell=cell if isinstance(cell,Cell) else Cell(cell)
            snapshot=State(range(len(archive['positions'])),np.broadcast_to(archive['masses'],(len(archive['positions']),)),
                archive['positions'],archive['velocities'],phase_cell,types=archive['types'],charges=archive['charges'],
                charge_velocities=charge_velocity)
            initial=motion.initialize(snapshot)
            if initial.charges!=snapshot.charges or initial.charge_velocities!=snapshot.charge_velocities:
                raise ValueError('saved charge phase violates its constraints')
            if motion.kinetic_energy(snapshot)!=metadata['charge_kinetic_energy']:
                raise ValueError('saved charge kinetic energy does not match its phase state')
        # Particle kind is explicit: later versions can also describe points.
        spheres = version in (17,18,24,25)
        ellipsoids = version in (21,22,23)
        finite = spheres or ellipsoids
        point_cache='velocity_forces_base_version' in metadata
        if point_cache!=(not finite and any(getattr(p,'velocity_dependent',False) for p in native_models)):
            raise ValueError('velocity-dependent point model requires saved integration state')
        if point_cache:lower=archive['integration_virial_lower']
        if finite:
            if version in (22,25) and (not isinstance(cell,Cell) or
                    not np.array_equal(archive['box'],cell.lengths) or 'chain_state' not in metadata):
                raise ValueError('rigid-particle NPT checkpoint requires a matching complete cell and ensemble state')
            lower = archive['integration_virial_lower'] if 'integration_virial_lower' in archive else None
            if version in (22,25) and lower is None:
                raise ValueError('rigid-particle NPT checkpoint requires the lower shear virial')
            if lower is not None and (lower.shape != (3,) or lower.dtype.kind not in 'fiu' or not np.isfinite(lower).all()):
                raise ValueError('checkpoint lower shear virial requires three finite components')
        if ellipsoids:
            orientations = archive['quaternions']
            if (orientations.shape != (len(archive['positions']),4) or orientations.dtype.kind not in 'fiu'
                    or not np.isfinite(orientations).all()
                    or np.any(abs(np.linalg.norm(orientations,axis=1)-1.) > 1e-14)):
                raise ValueError('checkpoint ellipsoid quaternions must be finite and normalized')
        frames = periodic_md(archive["positions"], archive["velocities"], cell,
                             masses=archive["masses"], model=model, bonds=bonds, angles=angles,
                             dihedrals=dihedrals, dt=metadata["dt"],
                             start_step=metadata["step"] if _start_step is None else _start_step,
                             steps=steps, workers=workers, extra_potentials=extra_terms, pressure=pressure,
                             npt=npt, _npt_rates=rates, integrator=integrator,
                             nvt=NoseHoover(**metadata["nvt"]) if metadata.get("nvt") else None,
                             _chain_state=json.dumps(metadata["chain_state"]) if "chain_state" in metadata else None,
                             _integrator_state=integration_state,
                             types=archive["types"] if version >= 6 else None, thermostat=thermostat,
                             _restart_forces=archive["integration_forces"] if thermostat is not None or finite or point_cache else None,
                             radii=archive['radii'] if spheres else None,
                             angular_velocities=archive['angular_velocities'] if spheres else None,
                             _restart_torques=archive['torques'] if finite else None,
                             _restart_virial=archive['integration_virial'] if finite or point_cache else None,
                             _restart_virial_lower=lower if finite or point_cache else None,
                             _restart_energy=(metadata['sphere_energy'] if spheres else
                                              metadata['ellipsoid_energy'] if ellipsoids else metadata['point_energy'] if point_cache else None),
                             semiaxes=archive['semiaxes'] if ellipsoids else None,
                             quaternions=archive['quaternions'] if ellipsoids else None,
                             angular_momenta=archive['angular_momenta'] if ellipsoids else None,
                             contact_history=metadata['contact_history'] if version in (18,24,25) else (),
                             charges=archive['charges'] if version >= 14 else None,
                             charge_velocities=charge_velocity,potentials=native_models,
                             constraints=Rattle(**metadata['constraints']) if metadata.get('constraints') else None)
    return frames

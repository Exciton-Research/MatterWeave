"""Array snapshots for native sphere integration, sharing the scalar force engine."""

from math import isfinite
from dataclasses import replace

import numpy as np

from .core import Cell, Evaluation, State, _history_models
from .finite_thermostats import steps as finite_steps,constrained_observables
from .constraints import Rattle
from .native import potential_spec
from .nhchains import NoseHoover,_NVTIntegrator
from .potentials import LennardJones, LennardJonesMixture, TabulatedPair
from .pressure import pressure_tensor
from .thermostat import Langevin


def _readonly(values):
    result = np.array(values,dtype=float,copy=True)
    result.flags.writeable = False
    return result


def sphere_frames(positions,velocities,box,*,masses,types,model,dt,steps,workers,bonds,angles,
                  dihedrals,start_step,charges,potentials,radii,angular_velocities,pressure,
                  restart_forces=None,restart_torques=None,restart_virial=None,restart_energy=None,contact_history=(),
                  nvt=None,thermostat=None,chain_state=None,npt=None,npt_rates=None,restart_virial_lower=None,constraints=None,
                  charge_velocities=None):
    from .array_md import Frame,RunSettings
    if type(workers) is not int or workers < 1 or type(start_step) is not int or start_step < 0:
        raise ValueError('sphere dynamics requires positive integer workers and a nonnegative integer start_step')
    if not isfinite(dt) or dt <= 0 or not isinstance(steps,int) or steps < 0:
        raise ValueError('sphere dynamics requires a positive finite timestep and nonnegative integer steps')
    if nvt is not None and not isinstance(nvt,NoseHoover):
        raise ValueError('sphere NVT requires a NoseHoover thermostat')
    if nvt is not None and npt is not None:
        raise ValueError('choose one sphere NVT or NPT ensemble')
    if thermostat is not None and (not isinstance(thermostat,Langevin) or nvt is not None or npt is not None):
        raise ValueError('sphere Langevin requires exclusive thermostat control')
    if thermostat is not None and thermostat.angmom is not None:
        raise ValueError('Langevin angmom requires ellipsoid angular momenta')
    if chain_state is not None and nvt is None and npt is None:
        raise ValueError('sphere thermostat chain state requires NVT or NPT')
    if npt_rates is not None and npt is None:
        raise ValueError('sphere pressure rates require NPT')
    if constraints is not None and (not isinstance(constraints,Rattle) or npt is not None):
        raise ValueError('sphere center constraints require Rattle and a fixed cell')
    if model is not None and not isinstance(model,(LennardJones,LennardJonesMixture,TabulatedPair)):
        raise ValueError('expected an LJ or tabulated primary pair model')
    if radii is None:
        raise ValueError('angular velocities require sphere radii')
    for name,values in (('masses',masses),('radii',radii),('positions',positions),('velocities',velocities)):
        if np.asarray(values).dtype.kind not in 'fiu':
            raise ValueError(f'sphere {name} requires finite numbers')
    if angular_velocities is not None and np.asarray(angular_velocities).dtype.kind not in 'fiu':
        raise ValueError('sphere angular velocities require finite numbers')
    if charge_velocities is not None and np.asarray(charge_velocities).dtype.kind not in 'fiu':
        raise ValueError('charge velocities require finite numbers')
    mass = _readonly(masses)
    n = len(positions)
    if mass.shape not in ((),(n,)):
        raise ValueError('sphere masses must be a scalar or one mass per particle')
    cell = box if isinstance(box,Cell) else Cell(box)
    state = State(range(n),np.broadcast_to(mass,(n,)),positions,velocities,cell,
        step=start_step,types=types,charges=charges,radii=radii,angular_velocities=angular_velocities,
        contact_history=contact_history,charge_velocities=charge_velocities)
    if constraints is not None:
        constraints.rows(state.ids)
    potentials = tuple(potentials)
    terms = tuple(p for p in (model,bonds,angles,dihedrals) if p is not None)+potentials
    cell_controls=tuple(p for p in terms if getattr(p,'updates_cell_at_end',False))
    if cell_controls and (npt is not None or constraints is not None):raise ValueError('cell relaxation requires exclusive box control without RATTLE constraints')
    for potential in terms:
        potential_spec(potential)
    _history_models(state,terms)
    from .charge_dynamics import charge_propagator
    charge_motion=charge_propagator(terms,state)
    saved = None
    cached = (restart_forces,restart_torques,restart_virial,restart_energy)
    if any(v is not None for v in cached):
        if any(v is None for v in cached):
            raise ValueError('sphere restart requires saved forces, torques, virial and energy')
        if npt is not None and restart_virial_lower is None:
            raise ValueError('sphere NPT restart requires the lower shear virial')
        saved = Evaluation(float(restart_energy),tuple(map(tuple,restart_forces)),tuple(restart_virial),
                           state.charges,tuple(map(tuple,restart_torques)),
                           virial_lower=tuple(restart_virial_lower) if restart_virial_lower is not None else None)
    lengths = _readonly(cell.lengths)
    settings = RunSettings(lengths,mass,model,bonds,dt,angles=angles,dihedrals=dihedrals,
        potentials=potentials,cell=cell if npt is not None or any(cell.tilts) or not all(cell.periodic) else None,
        nvt=nvt,npt=npt,thermostat=thermostat,constraints=constraints)
    labels = np.array(state.types,dtype=np.int64)
    labels.flags.writeable = False
    dof = 6*n-(len(constraints.bonds) if constraints is not None else 0)
    ensemble = _NVTIntegrator(nvt,n,dt,chain_state,start_step,dof=dof) if nvt is not None else None
    conservative = not any(getattr(term,'velocity_dependent',False) for term in terms)
    if npt is not None:
        from .finite_npt import _FiniteParticleNPT,pressure_steps
        ensemble = _FiniteParticleNPT(npt,state,dt,npt_rates,chain_state)
        frames = pressure_steps(state,terms,dt,steps,saved,ensemble)
    else:
        frames = finite_steps(state,terms,dt,steps,saved,ensemble,thermostat,constraints)
    for state,result in frames:
        reported,constraint_forces = constrained_observables(state,result,constraints)
        if npt is not None or cell_controls:
            settings = replace(settings,box=_readonly(state.cell.lengths),cell=state.cell)
        rotation = state.rotational_kinetic_energy
        if not isfinite(rotation):
            raise ValueError('rotational kinetic energy exceeds the finite range')
        extended = ensemble.energy(result.energy+state.kinetic_energy,state.cell.lengths) if ensemble is not None and conservative else None
        charge_kinetic=charge_motion.kinetic_energy(state) if charge_motion is not None else 0.
        if charge_motion is not None:
            if extended is not None:extended+=charge_kinetic
            elif ensemble is None and conservative and thermostat is None:extended=result.energy+state.kinetic_energy+charge_kinetic
        if getattr(charge_motion,'dissipates_energy',False):extended=None
        if extended is not None and not isfinite(extended):
            raise ValueError('sphere extended energy exceeds the finite range')
        yield Frame(state.step,_readonly(state.positions),_readonly(state.velocities),_readonly(result.forces),
            result.energy,state.kinetic_energy,settings=settings,types=labels,
            pressure_tensor=pressure_tensor(state,reported) if pressure else None,
            removed_dof=state.removed_dof+getattr(npt or nvt,'extra_dof',0),constraint_forces=(_readonly(constraint_forces) if constraint_forces is not None else None),
            charges=_readonly(state.charges),radii=_readonly(state.radii),angular_velocities=_readonly(state.angular_velocities),
            torques=_readonly(result.torques),rotational_kinetic_energy=rotation,integration_virial=result.virial,
            contact_history=state.contact_history,chain_state=ensemble.chain_state if ensemble is not None else None,
            extended_energy=extended,npt_rates=ensemble.rates if npt is not None else None,
            integration_virial_lower=result.virial_lower if result.virial_lower is not None else
                (result.virial[3:] if saved is None or state.step != start_step or restart_virial_lower is not None else None),
            charge_velocities=_readonly(state.charge_velocities) if state.charge_velocities is not None else None,
            charge_kinetic_energy=charge_kinetic)

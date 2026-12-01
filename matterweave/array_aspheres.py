"""Read-only array snapshots for native ellipsoid translation and rotation."""

import numpy as np
from dataclasses import replace
from math import isfinite

from .array_spheres import _readonly
from .core import Cell,Evaluation,State,evaluate,_rotational_dof
from .finite_thermostats import steps as _steps,constrained_observables
from .constraints import Rattle
from .native import potential_spec
from .nhchains import NoseHoover,_NVTIntegrator
from .potentials import LennardJones,LennardJonesMixture,TabulatedPair
from .pressure import pressure_tensor
from .thermostat import Langevin


def ellipsoid_frames(positions,velocities,box,*,masses,types,model,dt,steps,workers,bonds,angles,
                     dihedrals,start_step,charges,potentials,semiaxes,quaternions,angular_momenta,pressure,
                     restart_forces=None,restart_torques=None,restart_virial=None,restart_energy=None,
                     nvt=None,npt=None,npt_rates=None,chain_state=None,restart_virial_lower=None,thermostat=None,constraints=None,
                     charge_velocities=None):
    from .array_md import Frame,RunSettings

    if type(workers) is not int or workers < 1 or type(start_step) is not int or start_step < 0:
        raise ValueError('ellipsoid dynamics requires positive integer workers and nonnegative start_step')
    if not isfinite(dt) or dt <= 0 or type(steps) is not int or steps < 0:
        raise ValueError('ellipsoid dynamics requires a positive finite timestep and nonnegative integer steps')
    if nvt is not None and not isinstance(nvt,NoseHoover):
        raise ValueError('ellipsoid NVT requires a NoseHoover thermostat')
    if nvt is not None and npt is not None:
        raise ValueError('choose one ellipsoid NVT or NPT ensemble')
    if thermostat is not None and (not isinstance(thermostat,Langevin) or nvt is not None or npt is not None):
        raise ValueError('ellipsoid Langevin requires exclusive thermostat control')
    if thermostat is not None and thermostat.omega:
        raise ValueError('Langevin omega requires sphere radii and angular velocities')
    if chain_state is not None and nvt is None and npt is None:
        raise ValueError('ellipsoid chain state requires NVT or NPT')
    if npt_rates is not None and npt is None:
        raise ValueError('ellipsoid pressure rates require NPT')
    if constraints is not None and (not isinstance(constraints,Rattle) or npt is not None):
        raise ValueError('ellipsoid center constraints require Rattle and a fixed cell')
    if model is not None and not isinstance(model,(LennardJones,LennardJonesMixture,TabulatedPair)):
        raise ValueError('expected an LJ or tabulated primary pair model')
    if semiaxes is None:
        raise ValueError('ellipsoid dynamics requires semiaxes')
    for name,values in (('masses',masses),('positions',positions),('velocities',velocities),
                        ('semiaxes',semiaxes),('quaternions',quaternions),('angular_momenta',angular_momenta),
                        ('charge_velocities',charge_velocities)):
        if values is not None and np.asarray(values).dtype.kind not in 'fiu':
            raise ValueError(f'ellipsoid {name} requires finite numbers')
    mass = _readonly(masses)
    n = len(positions)
    if mass.shape not in ((),(n,)):
        raise ValueError('ellipsoid masses must be a scalar or one mass per particle')
    cell = box if isinstance(box,Cell) else Cell(box)
    state = State(range(n),np.broadcast_to(mass,(n,)),positions,velocities,cell,
        step=start_step,types=types,charges=charges,semiaxes=semiaxes,quaternions=quaternions,
        # Rotation contains scalar sums. Keep the same NumPy momentum
        # arithmetic for default zeros, Python-list input and loaded arrays.
        angular_momenta=np.zeros((n,3),dtype=float) if angular_momenta is None else np.asarray(angular_momenta,dtype=float),
        charge_velocities=charge_velocities)
    if constraints is not None:
        constraints.rows(state.ids)
    potentials = tuple(potentials)
    terms = tuple(p for p in (model,bonds,angles,dihedrals) if p is not None)+potentials
    cell_controls=tuple(p for p in terms if getattr(p,'updates_cell_at_end',False))
    if cell_controls and (npt is not None or constraints is not None):raise ValueError('cell relaxation requires exclusive box control without RATTLE constraints')
    from .charge_dynamics import charge_propagator
    charge_motion=charge_propagator(terms,state)
    for term in terms:
        potential_spec(term)
    cached = restart_forces,restart_torques,restart_virial,restart_energy
    saved = None
    if any(v is not None for v in cached):
        if any(v is None for v in cached):
            raise ValueError('ellipsoid restart requires saved forces, torques, virial and energy')
        if npt is not None and restart_virial_lower is None:
            raise ValueError('ellipsoid NPT restart requires the lower shear virial')
        if restart_virial_lower is None:
            # Version 21 originally stored only six virial components. Recover
            # the missing diagnostic without replacing its actual force cache.
            restart_virial_lower = evaluate(state,terms,virial=True).virial_lower
        saved = Evaluation(float(restart_energy),tuple(map(tuple,restart_forces)),tuple(restart_virial),
                           state.charges,tuple(map(tuple,restart_torques)),
                           virial_lower=tuple(restart_virial_lower) if restart_virial_lower is not None else None)
    settings = RunSettings(_readonly(cell.lengths),mass,model,bonds,dt,angles=angles,dihedrals=dihedrals,
        potentials=potentials,cell=cell if npt is not None or any(cell.tilts) or not all(cell.periodic) else None,
        nvt=nvt,npt=npt,thermostat=thermostat,constraints=constraints)
    axes = _readonly(state.semiaxes)
    labels = np.array(state.types,dtype=np.int64)
    labels.flags.writeable = False
    dof = 3*n+_rotational_dof(state)-(len(constraints.bonds) if constraints is not None else 0)
    ensemble = _NVTIntegrator(nvt,n,dt,chain_state,start_step,dof=dof) if nvt is not None else None
    if npt is not None:
        from .asphere_npt import _EllipsoidNPT,pressure_steps
        ensemble = _EllipsoidNPT(npt,state,dt,npt_rates,chain_state)
        frames = pressure_steps(state,terms,dt,steps,saved,ensemble)
    else:
        frames = _steps(state,terms,dt,steps,saved,ensemble,thermostat,constraints)
    conservative = not any(getattr(term,'velocity_dependent',False) for term in terms)
    for state,result in frames:
        reported,constraint_forces = constrained_observables(state,result,constraints)
        if npt is not None or cell_controls:
            settings = replace(settings,box=_readonly(state.cell.lengths),cell=state.cell)
        extended = ensemble.energy(result.energy+state.kinetic_energy,state.cell.lengths) if ensemble is not None and conservative else None
        charge_kinetic=charge_motion.kinetic_energy(state) if charge_motion is not None else 0.
        if charge_motion is not None:
            if extended is not None:extended+=charge_kinetic
            elif ensemble is None and conservative and thermostat is None:extended=result.energy+state.kinetic_energy+charge_kinetic
        if getattr(charge_motion,'dissipates_energy',False):extended=None
        if (not isfinite(state.kinetic_energy) or not isfinite(result.energy+state.kinetic_energy)
                or (extended is not None and not isfinite(extended))):
            raise ValueError('ellipsoid kinetic or extended energy exceeds the finite range')
        yield Frame(state.step,_readonly(state.positions),_readonly(state.velocities),_readonly(result.forces),
            result.energy,state.kinetic_energy,settings=settings,types=labels,
            pressure_tensor=pressure_tensor(state,reported) if pressure else None,charges=_readonly(state.charges),
            removed_dof=state.removed_dof+getattr(npt or nvt,'extra_dof',0),constraint_forces=(_readonly(constraint_forces) if constraint_forces is not None else None),
            semiaxes=axes,quaternions=_readonly(state.quaternions),angular_momenta=_readonly(state.angular_momenta),
            torques=_readonly(result.torques),rotational_kinetic_energy=state.rotational_kinetic_energy,
            integration_virial=result.virial,chain_state=ensemble.chain_state if ensemble is not None else None,
            integration_virial_lower=result.virial_lower if result.virial_lower is not None else result.virial[3:],
            npt_rates=ensemble.rates if npt is not None else None,extended_energy=extended,
            charge_velocities=_readonly(state.charge_velocities) if state.charge_velocities is not None else None,
            charge_kinetic_energy=charge_kinetic)

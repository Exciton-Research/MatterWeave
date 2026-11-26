"""Read-only array snapshots for native ellipsoid translation and rotation."""

import numpy as np
from dataclasses import replace
from math import isfinite

from .array_spheres import _readonly
from .core import Cell,Evaluation,State,evaluate,velocity_verlet
from .native import potential_spec
from .nhchains import NoseHoover,_NVTIntegrator
from .potentials import LennardJones,LennardJonesMixture,TabulatedPair
from .pressure import pressure_tensor
from .thermostat import Langevin


def ellipsoid_frames(positions,velocities,box,*,masses,types,model,dt,steps,workers,bonds,angles,
                     dihedrals,start_step,charges,potentials,semiaxes,quaternions,angular_momenta,pressure,
                     restart_forces=None,restart_torques=None,restart_virial=None,restart_energy=None,
                     nvt=None,npt=None,npt_rates=None,chain_state=None,restart_virial_lower=None,thermostat=None):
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
    if chain_state is not None and nvt is None and npt is None:
        raise ValueError('ellipsoid chain state requires NVT or NPT')
    if npt_rates is not None and npt is None:
        raise ValueError('ellipsoid pressure rates require NPT')
    if model is not None and not isinstance(model,(LennardJones,LennardJonesMixture,TabulatedPair)):
        raise ValueError('expected an LJ or tabulated primary pair model')
    if semiaxes is None:
        raise ValueError('ellipsoid dynamics requires semiaxes')
    for name,values in (('masses',masses),('positions',positions),('velocities',velocities),
                        ('semiaxes',semiaxes),('quaternions',quaternions),('angular_momenta',angular_momenta)):
        if values is not None and np.asarray(values).dtype.kind not in 'fiu':
            raise ValueError(f'ellipsoid {name} requires finite numbers')
    mass = _readonly(masses)
    n = len(positions)
    if mass.shape not in ((),(n,)):
        raise ValueError('ellipsoid masses must be a scalar or one mass per particle')
    cell = box if isinstance(box,Cell) else Cell(box)
    state = State(range(n),np.broadcast_to(mass,(n,)),positions,velocities,cell,
        step=start_step,types=types,charges=charges,semiaxes=semiaxes,quaternions=quaternions,angular_momenta=angular_momenta)
    potentials = tuple(potentials)
    terms = tuple(p for p in (model,bonds,angles,dihedrals) if p is not None)+potentials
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
        nvt=nvt,npt=npt,thermostat=thermostat)
    axes = _readonly(state.semiaxes)
    labels = np.array(state.types,dtype=np.int64)
    labels.flags.writeable = False
    ensemble = _NVTIntegrator(nvt,n,dt,chain_state,start_step,dof=6*n) if nvt is not None else None
    if npt is not None:
        from .asphere_npt import _EllipsoidNPT,pressure_steps
        ensemble = _EllipsoidNPT(npt,state,dt,npt_rates,chain_state)
        frames = pressure_steps(state,terms,dt,steps,saved,ensemble)
    else:
        frames = _steps(state,terms,dt,steps,saved,ensemble,thermostat)
    for state,result in frames:
        if npt is not None:
            settings = replace(settings,box=_readonly(state.cell.lengths),cell=state.cell)
        extended = ensemble.energy(result.energy+state.kinetic_energy,state.cell.lengths) if ensemble is not None else None
        if (not isfinite(state.kinetic_energy) or not isfinite(result.energy+state.kinetic_energy)
                or (extended is not None and not isfinite(extended))):
            raise ValueError('ellipsoid kinetic or extended energy exceeds the finite range')
        yield Frame(state.step,_readonly(state.positions),_readonly(state.velocities),_readonly(result.forces),
            result.energy,state.kinetic_energy,settings=settings,types=labels,
            pressure_tensor=pressure_tensor(state,result) if pressure else None,charges=_readonly(state.charges),
            semiaxes=axes,quaternions=_readonly(state.quaternions),angular_momenta=_readonly(state.angular_momenta),
            torques=_readonly(result.torques),rotational_kinetic_energy=state.rotational_kinetic_energy,
            integration_virial=result.virial,chain_state=ensemble.chain_state if ensemble is not None else None,
            integration_virial_lower=result.virial_lower if result.virial_lower is not None else result.virial[3:],
            npt_rates=ensemble.rates if npt is not None else None,extended_energy=extended)


def _steps(state,terms,dt,steps,saved,ensemble,thermostat):
    if ensemble is None:
        yield from velocity_verlet(state,terms,dt,steps,virial=True,_restart_evaluation=saved,thermostat=thermostat)
        return
    state,result = next(velocity_verlet(state,terms,dt,0,virial=True,_restart_evaluation=saved))
    yield state,result
    def thermalize(state):
        temperature = ensemble.settings.target(ensemble.step)
        scale = ensemble.chain.advance(2*state.kinetic_energy,ensemble.dof*temperature,temperature,
                                       ensemble.masses(ensemble.step),dt,ensemble.settings.tloop)
        return replace(state,velocities=tuple(tuple(v*scale for v in row) for row in state.velocities),
                       angular_momenta=tuple(tuple(l*scale for l in row) for row in state.angular_momenta))
    for _ in range(steps):
        ensemble.step = state.step+1
        state = thermalize(state)
        integration = velocity_verlet(state,terms,dt,1,virial=True,_restart_evaluation=result)
        next(integration)
        state,result = next(integration)
        integration.close()
        state = thermalize(state)
        yield state,result

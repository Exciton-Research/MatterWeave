"""Fixed-cell rigid-particle integration with full-body thermostat chains."""

from dataclasses import replace

from .core import velocity_verlet


def steps(state,terms,dt,count,saved,ensemble,thermostat):
    if ensemble is None:
        yield from velocity_verlet(state,terms,dt,count,virial=True,
                                   _restart_evaluation=saved,thermostat=thermostat)
        return
    state,result = next(velocity_verlet(state,terms,dt,0,virial=True,_restart_evaluation=saved))
    yield state,result

    def thermalize(state):
        temperature = ensemble.settings.target(ensemble.step)
        scale = ensemble.chain.advance(2*state.kinetic_energy,ensemble.dof*temperature,temperature,
                                       ensemble.masses(ensemble.step),dt,ensemble.settings.tloop)
        name = 'angular_momenta' if state.semiaxes is not None else 'angular_velocities'
        rotation = tuple(tuple(value*scale for value in row) for row in getattr(state,name))
        return replace(state,velocities=tuple(tuple(v*scale for v in row) for row in state.velocities),
                       **{name:rotation})

    for _ in range(count):
        ensemble.step = state.step+1
        state = thermalize(state)
        integration = velocity_verlet(state,terms,dt,1,virial=True,_restart_evaluation=result)
        next(integration)
        state,result = next(integration)
        integration.close()
        state = thermalize(state)
        yield state,result

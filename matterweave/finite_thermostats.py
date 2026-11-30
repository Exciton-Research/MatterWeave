"""Fixed-cell rigid-particle integration with full-body thermostat chains."""

from dataclasses import replace

from .core import velocity_verlet


def constrained_observables(state,result,constraints):
    if constraints is None:
        return result,None
    force,tally = constraints.forces(state.positions,state.velocities,result.forces,
        state.masses,state.cell,state.ids)
    return replace(result,virial=tuple(a+b for a,b in zip(result.virial,tally)),
        virial_lower=(tuple(a+b for a,b in zip(result.virial_lower,tally[3:]))
                      if result.virial_lower is not None else None)),force


def steps(state,terms,dt,count,saved,ensemble,thermostat,constraints=None):
    control = dict(constraints=constraints,_report_constraints=False)
    if ensemble is None:
        yield from velocity_verlet(state,terms,dt,count,virial=True,
                                   _restart_evaluation=saved,thermostat=thermostat,**control)
        return
    state,result = next(velocity_verlet(state,terms,dt,0,virial=True,_restart_evaluation=saved,**control))
    yield state,result
    control['_apply_end_steps']=False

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
        integration = velocity_verlet(state,terms,dt,1,virial=True,_restart_evaluation=result,**control)
        next(integration)
        state,result = next(integration)
        integration.close()
        state = thermalize(state)
        if any(getattr(p,'updates_velocities_at_end',False) or getattr(p,'updates_cell_at_end',False) for p in terms):
            from .one_way import end_step_state
            state=end_step_state(state,terms,dt=dt,evaluation=result)
        yield state,result

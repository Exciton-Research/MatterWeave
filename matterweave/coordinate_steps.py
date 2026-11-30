"""Ordered position operations between drift and the next force evaluation."""


def post_drift_state(state,potentials):
    from .reflection import ReflectingWalls
    for model in potentials:
        if isinstance(model,ReflectingWalls):state=model.reflect(state)
        elif getattr(model,'moves_positions_before_force',False):state=model.move(state)
    return state


def post_drift_arrays(positions,velocities,cell,potentials,*,masses,step):
    for model in potentials:
        if getattr(model,'moves_positions_before_force',False):positions,velocities=model.move_arrays(positions,velocities,cell,masses=masses,step=step)
        else:positions,velocities=model.reflect_arrays(positions,velocities,cell,masses=masses,step=step)
    return positions,velocities

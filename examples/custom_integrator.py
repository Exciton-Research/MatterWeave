"""Velocity Verlet expressed through MatterWeave's custom integration hooks.

Run from the repository root with python3 -m examples.custom_integrator.
"""

from matterweave import CustomIntegrator


def initial_integrate(context, state):
    velocity = context.velocities + .5*context.dt*context.forces/context.masses
    position = context.positions + context.dt*velocity
    return position, velocity, state


def final_integrate(context, state):
    velocity = context.velocities + .5*context.dt*context.forces/context.masses
    state["completed_steps"] += 1
    return velocity, state


def velocity_verlet():
    return CustomIntegrator("example-velocity-verlet-v1", initial_integrate,
                            final_integrate, {"completed_steps": 0})


if __name__ == "__main__":
    from matterweave.array_md import periodic_md

    def trap(positions, box):
        return .5*(positions**2).sum(), -positions

    for frame in periodic_md([[1., 0., 0.]], [[0., 0., 0.]], (8.,)*3,
                             extra_potentials={"trap-k1": trap},
                             integrator=velocity_verlet(), dt=.01, steps=100):
        pass
    print(frame.positions, frame.integrator_state)

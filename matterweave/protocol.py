"""Sequential, restartable simulation stages using the single-node engine."""

from contextlib import closing
from dataclasses import replace
import json


def parse_stages(data):
    from .runfile import _parse

    specs = data.get("stages")
    if not isinstance(specs, list) or not specs:
        raise ValueError("stages must be a nonempty array")
    if any(key in data for key in ("steps", "thermostat", "nvt", "npt", "minimize")):
        raise ValueError("put steps, temperature control and minimization inside each stage")
    if "box" not in data:
        raise ValueError("staged protocols require a periodic box")
    base = {key: value for key, value in data.items() if key != "stages"}
    stages, names = [], set()
    allowed = {"name", "steps", "dt", "thermostat", "nvt", "npt", "minimize", "constraints", "integrator"}
    for spec in specs:
        if not isinstance(spec, dict) or spec.keys() - allowed:
            raise ValueError("each stage needs a name and simulation or minimization settings")
        name = spec.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("stage names must be nonempty and unique")
        names.add(name)
        params = {key: value for key, value in spec.items() if key != "name"}
        if "minimize" in spec:
            if any(key in spec for key in ("thermostat", "nvt", "npt")) or spec.get("steps", 0) != 0:
                raise ValueError("a minimization stage must have zero dynamics steps and no thermostat")
            params["steps"] = 0
        elif "steps" not in spec:
            raise ValueError("a dynamics stage requires steps")
        stages.append((name, _parse(dict(base, **params))))
    return stages


def _models(run):
    from .native import split_potentials
    return split_potentials(run.potentials)


def run_protocol(run, *, steps=None, workers=1, pressure=False, on_minimize=None):
    """Yield global steps; each stage's ramp begins at its own step zero.

    Stage boundaries emit the new stage's initial frame at the same global
    step. This records changed settings and any minimization at that boundary.
    """
    if run.protocol is None:
        raise ValueError("run has no stages")
    return _advance(run.protocol, run.state, 0, 0, 0, steps, workers, pressure, on_minimize)


def _advance(spec, state, index, offset, global_step, budget, workers, pressure, on_minimize,
             resumed=None):
    from .array_md import periodic_md
    from .core import Cell, State
    from .minimization import minimize
    from .charge_schedule import ScheduledCharges

    stages = parse_stages(spec)
    if budget is None:
        budget = sum(run.steps for _, run in stages[index:])-offset
    if type(budget) is not int or budget < 0:
        raise ValueError("steps must be a nonnegative integer")
    remaining = sum(run.steps for _, run in stages[index:])-offset
    if budget > remaining:
        raise ValueError(f"protocol has only {remaining} dynamics steps remaining")
    last = None
    for i in range(index, len(stages)):
        name, run = stages[i]
        local_offset = offset if i == index else 0
        # Temperature/pressure ramps use the stage-local clock. Periodic
        # charge updates and scheduled velocity operations retain absolute steps.
        if any(type(p) is ScheduledCharges or getattr(p,'protocol_absolute_steps',False) for p in run.potentials):
            run=replace(run,potentials=tuple(replace(p,step_offset=p.step_offset+global_step-local_offset)
                if type(p) is ScheduledCharges or getattr(p,'protocol_absolute_steps',False) else p for p in run.potentials))
        if run.integrator is not None and getattr(run.integrator,'protocol_absolute_steps',False):
            run=replace(run,integrator=replace(run.integrator,step_offset=run.integrator.step_offset+global_step-local_offset))
        if run.minimize is not None and not (resumed is not None and i == index):
            result = minimize(state, run.potentials, run.minimize,constraints=run.constraints)
            if not result.converged:
                raise ValueError(f"stage {name!r}: minimization stopped at {result.reason}")
            state = result.state
            if on_minimize is not None:
                on_minimize(name, result)
        count = min(budget, run.steps-local_offset)
        if resumed is not None and i == index:
            frames = resumed(count)
        else:
            sphere_cache = (dict(_restart_forces=last.forces,_restart_torques=last.torques,
                                _restart_virial=last.integration_virial,_restart_energy=last.potential_energy)
                            if last is not None and (state.radii is not None or state.semiaxes is not None)
                            and run.minimize is None and run.thermostat is None
                            and last.settings.thermostat is None else {})
            if sphere_cache and run.npt is not None and last.integration_virial_lower is None:
                # Old finite-particle archives lack lower shear moments. A new
                # pressure stage can refresh forces without advancing history.
                sphere_cache = {}
            if sphere_cache:
                sphere_cache['_restart_virial_lower'] = last.integration_virial_lower
            from .registered_integrators import RegisteredIntegrator
            integration_phase={}
            if isinstance(run.integrator,RegisteredIntegrator) and last is not None and last.settings.integrator_name==run.integrator.name:
                integration_phase['_integrator_state']=run.integrator.continue_state(last.integrator_state)
            frames = periodic_md(state.positions, state.velocities, state.cell,
                                 masses=state.masses, types=state.types, charges=state.charges, dt=run.dt, steps=count,
                                 radii=state.radii,angular_velocities=state.angular_velocities,
                                 semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
                                 contact_history=state.contact_history,charge_velocities=state.charge_velocities,**sphere_cache,
                                 thermostat=run.thermostat, npt=run.npt, nvt=run.nvt,
                                 constraints=run.constraints, workers=workers, pressure=pressure,
                                 integrator=run.integrator,**integration_phase, **_models(run))
        begin = global_step
        with closing(frames):
            for frame in frames:
                local_step = frame.step  # Engine steps are local to this stage.
                absolute = begin + local_step-local_offset
                metadata = dict(spec=spec, stage=i, stage_step=local_step,
                                global_step=absolute)
                last = replace(frame, step=absolute, protocol_state=json.dumps(metadata, allow_nan=False))
                yield last
        budget -= count
        global_step += count
        if local_offset+count < run.steps:
            return
        # Enter the next stage even at a zero budget. Its initial frame is the
        # state a checkpoint must resume, and zero-step minimizations still run.
        state = State(range(len(last.positions)), last.settings.masses if last.settings.masses.ndim else
                      [float(last.settings.masses)]*len(last.positions), last.positions, last.velocities,
                      last.settings.cell or Cell(last.settings.box), step=global_step, types=last.types, charges=last.charges,
                      radii=last.radii,angular_velocities=last.angular_velocities,contact_history=last.contact_history,
                      semiaxes=last.semiaxes,quaternions=last.quaternions,angular_momenta=last.angular_momenta,
                      charge_velocities=last.charge_velocities)
        resumed = None


def restart_protocol(path, *, steps=None, workers=1, pressure=False, on_minimize=None):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        saved = meta["protocol"]
        if not isinstance(saved, dict) or set(saved) != {"spec", "stage", "stage_step", "global_step"}:
            raise ValueError("invalid protocol checkpoint")
        stages = parse_stages(saved["spec"])
        i, offset, absolute = saved["stage"], saved["stage_step"], saved["global_step"]
        if (type(i) is not int or not 0 <= i < len(stages) or type(offset) is not int or
                not 0 <= offset <= stages[i][1].steps or type(absolute) is not int or absolute < 0 or
                absolute != sum(run.steps for _, run in stages[:i])+offset or meta["step"] != absolute):
            raise ValueError("invalid protocol stage or completed step")

    def resumed(count):
        # The inner checkpoint uses the absolute step; integration targets use
        # the saved stage-local step. Adjust in memory without rewriting files.
        return _resume_stage(path, offset, count, workers, pressure)
    # Initial state is unused for the resumed stage and is reconstructed from
    # its final frame before advancing to the next stage.
    return _advance(saved["spec"], None, i, offset, absolute, steps, workers, pressure,
                    on_minimize, resumed=resumed)


def _resume_stage(path, offset, count, workers, pressure):
    from .checkpoint import restart
    # restart() accepts a private step override so schedules use stage-local time.
    return restart(path, steps=count, workers=workers, pressure=pressure,
                   _single_stage=True, _start_step=offset)

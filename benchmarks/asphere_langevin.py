"""Native rotational Langevin dissipation, equilibrium and reference controls."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,Langevin,State,velocity_verlet
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.rotation import quaternion,to_body,to_space
from benchmarks.ellipsoids import reference,system


def native(state,term,bath,dt,steps):
    return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
        potentials=[term],thermostat=bath,dt=dt,steps=steps,pressure=True))


def continuation(path,frames):
    mid = len(frames)//2
    save_checkpoint(path,frames[mid])
    actual = list(restart(path,steps=len(frames)-mid-1,pressure=True))
    assert len(actual) == len(frames[mid:])
    for a,b in zip(actual,frames[mid:]):
        for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        assert a.pressure_tensor == b.pressure_tensor and a.settings.thermostat == b.settings.thermostat


def cold_control(args,name,state,term,bath,dt):
    steps = round(.1/dt)
    with TemporaryDirectory() as tmp:
        _,atoms = reference(Path(tmp),args.lmp,state,term,dt,steps,thermostat=bath)
    frames = native(state,term,bath,dt,steps)
    errors = np.zeros(6)
    for frame,snapshot in zip(frames,atoms):
        errors = np.maximum(errors,[np.max(abs(frame.positions-snapshot[:,1:4])),
            np.max(abs(frame.velocities-snapshot[:,4:7])),np.max(abs(frame.forces-snapshot[:,7:10])),
            np.max(abs(frame.quaternions-snapshot[:,10:14])),np.max(abs(frame.angular_momenta-snapshot[:,14:17])),
            np.max(abs(frame.torques-snapshot[:,17:20]))])
    if max(errors) > 2e-6:
        raise AssertionError(f'{name}: {errors}')
    continuation(args.out/f'{name}.npz',frames)
    row = dict(case=name,frames=len(frames),dt=dt,exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_force','max_quaternion','max_angular_momentum','max_torque'),map(float,errors))))
    print(json.dumps(row),flush=True)
    return row


def reference_frame_convention(args,state,term):
    bath = Langevin(0.,.2,512,angmom=1.)
    with TemporaryDirectory() as tmp:
        _,atoms = reference(Path(tmp),args.lmp,state,term,.001,0,thermostat=bath)
    snapshot = atoms[0]
    actual = np.array(next(velocity_verlet(state,[term],.001,0,thermostat=bath))[1].torques)
    expected = -np.array(state.angular_momenta)/bath.damp
    reference_formula = -np.array(state.principal_moments_of_inertia)*np.array(state.spin_angular_velocities)/bath.damp
    native_error = float(np.max(abs(actual-expected)))
    difference = float(np.max(abs(snapshot[:,17:20]-expected)))
    formula_error = float(np.max(abs(snapshot[:,17:20]-reference_formula)))
    if native_error > 1e-14:
        raise AssertionError(f'body drag analytic error: {native_error}')
    return dict(native_isotropic_drag_error=native_error,reference_body_drag_difference=difference,
        reference_lab_diagonal_formula_error=formula_error,
        convention='Reference multiplies space angular velocity by unrotated principal moments; native isotropic body drag is -angmom*L/damp and rotates principal-axis noise into space. No reference mismatch is hidden.')


def equilibrium():
    count = 64
    shapes = [(.5,.8,1.1),(.7,.6,.9)]*(count//2)
    rng = np.random.default_rng(51712)
    state = State(range(count),[1.,2.]*(count//2),np.zeros((count,3)),np.zeros((count,3)),
        semiaxes=shapes,quaternions=[quaternion(row) for row in rng.normal(size=(count,4))])
    bath = Langevin(.5,.1,99127,angmom=1.5)
    trans,rot,axes = [],[],[]
    dt,steps,burn,every = .001,6000,1000,25
    for current,_ in velocity_verlet(state,[],dt,steps,thermostat=bath):
        if current.step >= burn and current.step % every == 0:
            body = np.array([to_body(q,l) for q,l in zip(current.quaternions,current.angular_momenta)])
            v = np.array(current.velocities)
            trans.extend(.5*np.array(current.masses)*np.sum(v*v,axis=1))
            principal = body*body/np.array(current.principal_moments_of_inertia)
            rot.extend(.5*principal.sum(axis=1))
            axes.append(principal.mean(axis=0))
    axes = np.mean(axes,axis=0)
    trans,rot = np.array(trans),np.array(rot)
    target_mean,target_variance = 1.5*bath.temperature,1.5*bath.temperature**2
    if (np.max(abs(axes/bath.temperature-1)) > .06 or
            max(abs(trans.mean()/target_mean-1),abs(rot.mean()/target_mean-1)) > .06 or
            max(abs(trans.var()/target_variance-1),abs(rot.var()/target_variance-1)) > .15):
        raise AssertionError(f'equilibrium: axes={axes}, Ktrans={trans.mean(),trans.var()}, Krot={rot.mean(),rot.var()}')
    return dict(particles=count,dt=dt,steps=steps,burn_steps=burn,sample_every=every,
        samples_per_energy=len(trans),temperature=bath.temperature,body_axis_temperatures=axes.tolist(),
        mean_translational_energy=float(trans.mean()),mean_rotational_energy=float(rot.mean()),
        variance_translational_energy=float(trans.var()),variance_rotational_energy=float(rot.var()),
        expected_mean=target_mean,expected_variance=target_variance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state,term = system()
    # Zero interactions isolate thermostat equations and the frame convention.
    cold = replace(term,coefficients=[(a,b,0.,s,c) for a,b,e,s,c in term.coefficients])
    sphere = replace(state,semiaxes=[(.5,.5,.5)]*len(state.ids))
    principal = replace(state,quaternions=[(1.,0.,0.,0.)]*len(state.ids),
        angular_momenta=[(0.,0.,.1)]*len(state.ids))
    rows = []
    for initial,name,factor in ((sphere,'spheres',10/3),(principal,'principal-axis',1.)):
        for dt in (.002,.001):
            rows.append(cold_control(args,f'{name}-{dt}',initial,cold,Langevin(0.,.2,512,angmom=factor),dt))
    axes = [(.6,.7,.9) if t == 3 else a for t,a in zip(state.types,state.semiaxes)]
    warm = replace(state,semiaxes=axes)
    term = replace(term,well_depths=[(1,1.,.8,.4),(2,.7,1.2,.5),(3,.8,1.1,.6)])
    for factor in (None,1.,10/3):
        bath = Langevin(.04,.2,517,angmom=factor,final_temperature=.08,ramp_steps=50,
                        particles=tuple(range(0,len(state.ids),2)),zero=True)
        frames = native(warm,term,bath,.001,100)
        continuation(args.out/f'stochastic-{factor}.npz',frames)
    analytic = reference_frame_convention(args,state,cold)
    data = dict(python=platform.python_version(),numpy=np.__version__,reference_controls=rows,
        stochastic_exact_restarts=3,reference_frame_convention=analytic,equilibrium=equilibrium(),
        conventions='Reduced units; body-axis fluctuation-dissipation, torque in laboratory frame; independent absolute-step uniform noise streams; original translational stream unchanged. Reference stochastic draws differ, so finite-temperature validation uses distributions rather than identical trajectories.')
    (args.out/'results.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__ == '__main__':
    main()

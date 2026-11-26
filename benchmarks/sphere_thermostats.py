"""Full-body sphere thermostats versus LAMMPS, energy and thermal statistics."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,GranularContact,Langevin,LennardJones,NoseHoover,State,velocity_verlet
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.sphere_contacts import reference


def native(state,term,dt,steps,**control):
    interactions = dict(model=term) if isinstance(term,LennardJones) else dict(potentials=[term])
    return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        radii=state.radii,angular_velocities=state.angular_velocities,dt=dt,steps=steps,
        pressure=True,**interactions,**control))


def continuation(path,frames):
    midpoint = len(frames)//2
    save_checkpoint(path,frames[midpoint])
    actual = list(restart(path,steps=len(frames)-midpoint-1,pressure=True))
    assert len(actual) == len(frames[midpoint:])
    for a,b in zip(actual,frames[midpoint:]):
        for name in ('positions','velocities','forces','angular_velocities','torques'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        assert a.contact_history == b.contact_history and a.chain_state == b.chain_state
        assert a.extended_energy == b.extended_energy and a.pressure_tensor == b.pressure_tensor


def compare(args,name,state,term,dt,steps,*,nvt=None,thermostat=None):
    if nvt is not None:
        final = nvt.final_temperature if nvt.final_temperature is not None else nvt.temperature
        fixes = ['unfix integrate',f'fix integrate all nvt/sphere temp {nvt.temperature} {final} {nvt.tdamp} '
                 f'tchain {nvt.tchain} tloop {nvt.tloop}','compute_modify integrate_temp extra/dof 0']
    else:
        if thermostat.temperature != 0 or thermostat.final_temperature not in (None,0.):
            raise ValueError('matched Langevin trajectories require zero temperature; use distributions for noise')
        fixes = [f'fix bath all langevin 0 0 {thermostat.damp} {thermostat.seed} omega '+
                 ('yes' if thermostat.omega else 'no')]
    with TemporaryDirectory() as tmp:
        thermo,atoms = reference(Path(tmp),args.lmp,state,term,dt,steps,extra_fixes=fixes)
    frames = native(state,term,dt,steps,nvt=nvt,thermostat=thermostat)
    errors = np.zeros(7)
    for frame,row,snapshot in zip(frames,thermo,atoms):
        errors = np.maximum(errors,[np.max(abs(frame.positions-snapshot[:,1:4])),
            np.max(abs(frame.velocities-snapshot[:,4:7])),np.max(abs(frame.forces-snapshot[:,7:10])),
            np.max(abs(frame.angular_velocities-snapshot[:,10:13])),np.max(abs(frame.torques-snapshot[:,13:16])),
            abs(frame.kinetic_energy-row[1]-row[2]),np.max(abs(np.array(frame.pressure_tensor)-row[4:10]))])
    if max(errors) > 1e-8:
        raise AssertionError(f'{name}: {errors}')
    continuation(args.out/f'{name}.npz',frames)
    row = dict(case=name,particles=len(state.ids),frames=len(frames),dt=dt,exact_restart=True,
        max_contact_records=max(map(lambda f:len(f.contact_history),frames)),
        **dict(zip(('max_position','max_velocity','max_force','max_angular_velocity','max_torque',
                    'max_kinetic_energy','max_pressure'),map(float,errors))))
    print(json.dumps(row),flush=True)
    return row


def energy_checks(args,state,term):
    rows = []
    for chain in (1,3):
        settings = NoseHoover(.1,.2,tchain=chain,tloop=2)
        errors = []
        for dt in (.004,.002):
            frames = native(state,term,dt,round(.2/dt),nvt=settings)
            errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames)/len(state.ids))
        if errors[1] > .3*errors[0]:
            raise AssertionError(f'NVT extended energy: {errors}')
        continuation(args.out/f'energy-chain-{chain}.npz',frames)
        rows.append(dict(chain=chain,dt=[.004,.002],extended_energy_errors_per_particle=errors,
                         refined_ratio=errors[1]/errors[0],exact_restart=True))
    return rows


def analytic_drag():
    initial = State([0],[2.],[[0.,0.,0.]],[[.1,0.,0.]],radii=[.7],angular_velocities=[(.2,.3,-.1)])
    bath = Langevin(0.,.2,91,omega=True)
    dt,steps = .001,100
    last,_ = list(velocity_verlet(initial,[],dt,steps,thermostat=bath))[-1]
    h = dt*(10/3)/bath.damp
    expected = np.array(initial.angular_velocities)*(1-h/2)**2*(1-h)**(steps-1)
    error = float(np.max(abs(np.array(last.angular_velocities)-expected)))
    if error > 1e-14:
        raise AssertionError(f'analytic discrete sphere drag: {error}')
    return error


def equilibrium():
    n = 64
    initial = State(range(n),[1.,2.]*(n//2),np.zeros((n,3)),np.zeros((n,3)),
        radii=[.4,.7]*(n//2),angular_velocities=np.zeros((n,3)))
    bath = Langevin(.5,.2,99127,omega=True)
    trans,rot = [],[]
    for state,_ in velocity_verlet(initial,[],.001,6000,thermostat=bath):
        if state.step >= 1000 and state.step % 25 == 0:
            trans.extend(.5*np.array(state.masses)*np.sum(np.array(state.velocities)**2,axis=1))
            rot.extend(.5*np.array(state.moments_of_inertia)*np.sum(np.array(state.angular_velocities)**2,axis=1))
    trans,rot = np.array(trans),np.array(rot)
    if max(abs(trans.mean()/.75-1),abs(rot.mean()/.75-1)) > .06:
        raise AssertionError(f'sphere equilibrium means: {trans.mean()}, {rot.mean()}')
    if max(abs(trans.var()/.375-1),abs(rot.var()/.375-1)) > .15:
        raise AssertionError(f'sphere equilibrium variances: {trans.var()}, {rot.var()}')
    return dict(particles=n,dt=.001,steps=6000,burn_steps=1000,sample_every=25,samples_per_energy=len(trans),
        temperature=.5,mean_translational_energy=float(trans.mean()),mean_rotational_energy=float(rot.mean()),
        variance_translational_energy=float(trans.var()),variance_rotational_energy=float(rot.var()),
        expected_mean=.75,expected_variance=.375)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(98221)
    sites = np.array([(i,j,k) for i in range(3) for j in range(3) for k in range(3)])
    fluid = State(range(27),rng.uniform(1.,2.,27),1.+3.*sites,rng.normal(0.,.2,(27,3)),Cell([12.]*3),
        radii=rng.uniform(.4,.6,27),angular_velocities=rng.normal(0.,.3,(27,3)))
    pair = LennardJones(.2,1.,4.5)
    controls = [dict(nvt=NoseHoover(.1,.2,tchain=1)),dict(nvt=NoseHoover(.1,.2,tchain=3,tloop=2)),
        dict(nvt=NoseHoover(.06,.2,tchain=3,tloop=2,final_temperature=.12,ramp_steps=100)),
        dict(thermostat=Langevin(0.,.2,91,omega=True))]
    rows = [compare(args,name,fluid,pair,.001,100,**control) for name,control in
            zip(('fluid-nvt-single','fluid-nvt-chains','fluid-nvt-ramp','fluid-langevin-cold'),controls)]
    impact = State([0,1],[1.,2.],[[1.,1.,1.],[1.9,1.,1.]],[[.2,.1,0.],[-.1,0.,0.]],
        Cell([8.]*3),radii=[.5,.5],angular_velocities=[(0.,0.,1.),(0.,0.,-.2)])
    for method,history in (('hooke',False),('hooke',True),('hertz',True)):
        name = method+('-history' if history else '')
        contacts = GranularContact(100.,normal_damping=1.,tangential_damping=2.,friction=.5,
                                  method=method,history=history)
        rows.append(compare(args,name+'-nvt',impact,contacts,.0005,80,nvt=NoseHoover(.1,.2,tchain=3,tloop=2)))
        rows.append(compare(args,name+'-langevin',impact,contacts,.0005,80,thermostat=Langevin(0.,.2,91,omega=True)))
        for control in (dict(nvt=NoseHoover(.08,.2,tchain=3,final_temperature=.12,ramp_steps=60)),
                dict(thermostat=Langevin(.08,.2,91,omega=True,particles=[1],zero=True,
                                        final_temperature=.12,ramp_steps=60))):
            frames = native(impact,contacts,.0005,80,**control)
            continuation(args.out/f'{name}-stochastic-{bool(control.get("thermostat"))}.npz',frames)
            assert all(f.extended_energy is None for f in frames)
    data = dict(python=platform.python_version(),numpy=np.__version__,comparisons=rows,
        energy_convergence=energy_checks(args,fluid,pair),analytic_drag_error=analytic_drag(),equilibrium=equilibrium(),
        additional_ramp_and_stochastic_restarts=6,
        conventions='3D solid spheres, I=2*m*r^2/5; full 6N NVT thermostat; Langevin omega uses 10/3 damping and sqrt(10/3) noise; center translational pressure; half-step integration forces/torques; contact memory advanced once per step. No conserved extended energy is claimed for dissipative/history contacts. Native/reference stochastic streams differ.')
    (args.out/'results.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__ == '__main__':
    main()

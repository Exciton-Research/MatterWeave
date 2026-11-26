"""Gravity, planar frictional walls and rolling versus LAMMPS and analytic limits."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,GranularContact,GranularPlane,State,UniformField
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.sphere_contacts import reference


def compare(args,name,state,wall,field,steps,dt):
    pair = GranularContact(normal_stiffness=1000.)
    fixes = ['fix gravity all gravity 1 vector 0 0 -1']
    if wall.method == 'hooke':
        tangent = ('linear_history 300 .5 .4' if wall.history else 'linear_nohistory .5 .4')
        law = f'hooke 1000 20 tangential {tangent} damping mass_velocity'
    else:
        law = 'hertz 1000 20 tangential mindlin 300 .5 0 damping viscoelastic'
    fixes += [f'fix plane all wall/gran granular {law} zplane 0 NULL'+
              (' shear x .2' if wall.wall_velocity[0] else '')]
    with TemporaryDirectory() as tmp:
        thermo,snapshots = reference(Path(tmp),args.lmp,state,pair,dt,steps,extra_fixes=fixes)
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,radii=state.radii,
        angular_velocities=state.angular_velocities,potentials=[pair,wall,field],dt=dt,steps=steps,pressure=True))
    error = np.zeros(7)
    for f,row,atoms in zip(frames,thermo,snapshots):
        error = np.maximum(error,[np.max(abs(f.positions-atoms[:,1:4])),np.max(abs(f.velocities-atoms[:,4:7])),
            np.max(abs(f.forces-atoms[:,7:10])),np.max(abs(f.angular_velocities-atoms[:,10:13])),
            np.max(abs(f.torques-atoms[:,13:16])),abs(f.kinetic_energy-row[1]-row[2]),
            np.max(abs(np.array(f.pressure_tensor)-row[4:10]))])
    if np.max(error) > 1e-8:
        raise AssertionError(f'{name}: {error}')
    checkpoint = args.out/f'{name}.npz'
    middle = steps//2
    save_checkpoint(checkpoint,frames[middle])
    for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
        for key in ('positions','velocities','forces','angular_velocities','torques'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        assert a.contact_history == b.contact_history
        assert a.potential_energy == b.potential_energy
    result = dict(case=name,particles=len(state.ids),frames=len(frames),max_position=float(error[0]),
        max_velocity=float(error[1]),max_force=float(error[2]),max_spin=float(error[3]),max_torque=float(error[4]),
        max_kinetic_energy=float(error[5]),max_pressure_tensor=float(error[6]),exact_restart=True)
    if name == 'loaded-rolling':
        result['rolling_velocity_error'] = abs(frames[-1].velocities[0,0]-.2*5/7)
        result['rolling_spin_error'] = abs(frames[-1].angular_velocities[0,1]-(.2*5/7)/.5)
        if result['rolling_velocity_error'] > 2e-6:
            raise AssertionError(result)
    print(json.dumps(result),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state = State([0],[1.],[[2.,2.,.499]],[[.2,0.,0.]],Cell([8.]*3,periodic=[True,True,False]),radii=[.5])
    wall = GranularPlane(normal_stiffness=1000.,normal_damping=20.,tangential_damping=10.,
        tangential_stiffness=300.,friction=.4,history=True)
    field = UniformField(acceleration=[0.,0.,-1.])
    results = [compare(args,'loaded-rolling',state,wall,field,5000,.0002)]
    belt = replace(wall,history=False,wall_velocity=[.2,0.,0.])
    results.append(compare(args,'moving-belt',replace(state,velocities=[[0.,0.,0.]]),belt,field,2000,.0002))
    bounce = replace(wall,method='hertz',friction=0.)
    results.append(compare(args,'hertz-bounce',replace(state,positions=[[2.,2.,1.]],velocities=[[0.,0.,-.1]]),
                           bounce,field,5000,.0002))
    # Uniform acceleration plus a mass-independent force: exact constant-a motion.
    states = State([0,1],[1.,2.],[[1.,2.,3.],[4.,2.,3.]],[[.1,0.,0.],[-.1,0.,0.]],
                   Cell([8.]*3,periodic=[True,True,False]),radii=[.5,.5])
    field = UniformField(acceleration=[0.,0.,-1.],force=[.1,0.,0.])
    pair = GranularContact()
    with TemporaryDirectory() as tmp:
        thermo,snapshots = reference(Path(tmp),args.lmp,states,pair,.001,100,
            extra_fixes=['fix gravity all gravity 1 vector 0 0 -1','fix drive all addforce .1 0 0'])
    frames = list(periodic_md(states.positions,states.velocities,states.cell,masses=states.masses,radii=states.radii,
        potentials=[pair,field],dt=.001,steps=100))
    last = frames[-1]
    expected = np.array(states.positions)+.1*np.array(states.velocities)+.5*.1**2*np.array([[.1,0.,-1.],[.05,0.,-1.]])
    analytic_error = float(np.max(abs(last.positions-expected)))
    reference_error = max(float(np.max(abs(f.positions-a[:,1:4]))) for f,a in zip(frames,snapshots))
    assert analytic_error < 1e-13 and reference_error < 1e-13
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        lammps_reference='22 Jul 2025 Update 4; modular wall/gran granular models',comparisons=results,
        uniform_field=dict(analytic_position_error=analytic_error,lammps_position_error=reference_error),
        notes='Reduced units; fixed one-sided planes; separate wall shear memory; body/wall virials excluded. Modular wall reference avoids the pre-July-2026 classic wall tangential-force bug.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

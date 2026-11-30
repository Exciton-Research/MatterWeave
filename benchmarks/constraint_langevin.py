"""Constrained Langevin drag, temperature statistics and exact continuation."""

import argparse
import json
from math import exp,sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,Langevin,Rattle,State,kinetic_temperature
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.native_physics import reference


def continuation(path,frames):
    middle = (len(frames)-1)//2
    save_checkpoint(path,frames[middle])
    actual = list(restart(path,steps=len(frames)-1-middle,pressure=True))
    if len(actual) != len(frames)-middle:
        raise AssertionError('restart count')
    for a,b in zip(actual,frames[middle:]):
        for name in ('positions','velocities','forces','constraint_forces'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor != b.pressure_tensor:
            raise AssertionError('restart pressure')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    for masses in ((1.,1.),(1.,2.)):
        s = State((0,1),masses,((1.,1.,1.),(2.,1.,1.)),((.1,.2,.3),)*2,
                  Cell((8.,)*3),types=(1,1) if masses[0] == masses[1] else (1,2))
        for damp in (.05,.2):
            for dt in (.001,.0005):
                steps = round(.02/dt)
                constraints,bath = Rattle(((0,1,1.),)),Langevin(0.,damp,17)
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,
                    constraints=constraints,thermostat=bath,dt=dt,steps=steps,pressure=True))
                commands = ['pair_style zero 3.5','pair_coeff * *','bond_style harmonic','bond_coeff 1 0 1']
                fixes = [f'fix bath all langevin 0 0 {damp} 17','fix constrained all rattle 1e-12 200 0 b 1']
                with TemporaryDirectory() as tmp:
                    thermo,atoms = reference(Path(tmp),args.lmp,s,dict(bonds=[(0,1,1)]),commands,dt,steps,fixes=fixes)
                maximum = np.zeros(4)
                for f,t,a in zip(frames,thermo,atoms):
                    maximum = np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
                        np.max(abs(f.forces-a[:,7:10])),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
                # SHAKE obtains its source force from position differences/dt^2;
                # even a rigid translation carries amplified coordinate roundoff.
                force_roundoff = 32*np.finfo(float).eps*max(s.cell.lengths)*max(masses)/dt**2
                if max(maximum[[0,1,3]]) > 3e-10 or maximum[2] > force_roundoff:
                    raise AssertionError(('source constrained drag',masses,damp,dt,maximum))
                name = f'drag-{masses[1]}-{damp}-{dt}'
                continuation(args.out/(name+'.npz'),frames)
                expected = np.asarray(s.velocities)*exp(-.02/damp)
                row = dict(case=name,frames=len(frames),exact_restart=True,
                    **dict(zip(('max_position','max_velocity','max_force','max_pressure'),map(float,maximum))),
                    source_constraint_force_roundoff_bound=force_roundoff,
                    continuous_drag_velocity_error=float(np.max(abs(frames[-1].velocities-expected))))
                print(json.dumps(row),flush=True)
                records.append(row)
            if records[-1]['continuous_drag_velocity_error'] > .53*records[-2]['continuous_drag_velocity_error']:
                raise AssertionError('continuous drag must converge under timestep refinement')
    count = 64
    x = []
    for i in range(count):
        base = np.array((2.+3.*(i%4),2.+3.*((i//4)%4),2.+3.*(i//16)))
        x.extend((base,base+(1.,0.,0.)))
    x = np.asarray(x)
    constraints = Rattle(tuple((2*i,2*i+1,1.) for i in range(count)))
    values,distance,velocity = [],0.,0.
    last = None
    for f in periodic_md(x,np.zeros_like(x),Cell((16.,)*3),masses=np.tile((1.,2.),count),
        constraints=constraints,thermostat=Langevin(.5,.05,17),dt=.001,steps=1500,pressure=True):
        delta = f.positions[::2]-f.positions[1::2]
        distance = max(distance,float(np.max(abs(np.linalg.norm(delta,axis=1)-1.))))
        velocity = max(velocity,float(np.max(abs(np.sum(delta*(f.velocities[::2]-f.velocities[1::2]),axis=1)))))
        if f.step >= 500:
            values.append(kinetic_temperature(f))
        last = f
    mean = float(np.mean(values))
    dof = 6*count-count
    # Account conservatively for temporal correlation over two damping times.
    effective = (len(values)-1)*.001/(2*.05)
    stderr = .5*sqrt(2/(dof*effective))
    if abs(mean-.5) > 5*stderr or distance > 2e-12 or velocity > 2e-9:
        raise AssertionError(('constrained temperature',mean,stderr,distance,velocity))
    save_checkpoint(args.out/'thermal-final.npz',last)
    results = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,
        statistics=dict(molecules=count,dof=dof,target_temperature=.5,mean_temperature=mean,samples=len(values),
                        conservative_standard_error=stderr,max_distance_error=distance,max_tangent_velocity_error=velocity),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial RIGID',
        conventions='Matched source deterministic zero-temperature Langevin drag with RATTLE. '
            'Finite-temperature native noise uses its own absolute-step stream, so stochastic trajectories '
            'are checked by constraint identities and equilibrium statistics rather than matched random draws. '
            'Native continuous constraint virial differs from source finite-step impulse virial in general; '
            'the translated-dimer drag controls have no physical centripetal constraint load. '
            'The equilibrium-temperature bound accounts conservatively for correlated samples.')
    (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()

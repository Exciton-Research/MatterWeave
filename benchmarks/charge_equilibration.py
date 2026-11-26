"""Matched QEq charges, conservative forces, trajectories and exact restarts."""

import argparse
from dataclasses import replace
import json
from math import fsum, sqrt
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import Cell, ChargeEquilibration, State, evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart, save_checkpoint
from benchmarks.native_physics import reference


def system(side, skew=False):
    rng = np.random.default_rng(731)
    sites = np.array([(i,j,k) for i in range(side) for j in range(side) for k in range(side)])
    x = (sites+.3)*1.8+rng.uniform(-.16,.16,sites.shape)
    types = 1+sites.sum(axis=1)%2
    v = rng.normal(0.,.08,x.shape)
    v -= v.mean(axis=0)
    return State(range(len(x)),np.where(types == 1,1.,2.),x,v,
        Cell([side*1.8]*3,[.4,-.3,.2] if skew else [0.]*3),types=types)


def model(method):
    rows = [(1,2.,60.),(2,4.,75.)]
    if method == 'shielded':
        rows = [(*row,gamma) for row,gamma in zip(rows,(.8,1.2))]
    return ChargeEquilibration(rows,cutoff=3.2,method=method,
        coupling=14.4 if method == 'shielded' else 1.,tolerance=1e-12,max_iterations=300)


def lammps_commands(directory, state, term):
    (directory/'charge.params').write_text('1 2 60 .8 0 0\n2 4 75 1.2 0 0\n')
    if term.method == 'point':
        commands = [f'pair_style coul/cut {term.cutoff}','pair_coeff * *']
    else:
        # coul/shield omits same-molecule pairs. Give every particle its own
        # molecule so its electrostatic kernel covers exactly the QEq matrix.
        commands = [f'set atom {i+1} mol {i+1}' for i in range(len(state.ids))]
        commands += [f'pair_style coul/shield {term.cutoff} 1',
            'pair_coeff 1 1 .8',f'pair_coeff 1 2 {sqrt(.8*1.2):.17g}',
            'pair_coeff 2 2 1.2',f'dielectric {1/14.4:.17g}']
    commands += [f'fix charges all qeq/{term.method} 1 {term.cutoff} 1e-13 1000 charge.params']
    return commands


def self_energy(types, charges):
    return fsum((2. if t == 1 else 4.)*q+.5*(60. if t == 1 else 75.)*q*q
                for t,q in zip(types,charges))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows = []
    for method in ('point','shielded'):
        term = model(method)
        for side,skew,steps in ((4,False,30),(4,True,0),(6,False,0)):
            state = system(side,skew)
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                thermo,atoms = reference(root,args.lmp,state,{},lammps_commands(root,state,term),
                                        .002,steps,charges=True)
            frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
                types=state.types,charges=state.charges,potentials=[term],dt=.002,steps=steps,pressure=True))
            errors = np.zeros(6)
            for frame,row,snapshot in zip(frames,thermo,atoms):
                errors = np.maximum(errors,[np.max(abs(frame.charges-snapshot[:,10])),
                    np.max(abs(frame.positions-snapshot[:,1:4])),np.max(abs(frame.velocities-snapshot[:,4:7])),
                    abs(frame.potential_energy-(row[1]+self_energy(state.types,snapshot[:,10]))),
                    np.max(abs(frame.forces-snapshot[:,7:10])),
                    np.max(abs(np.array(frame.pressure_tensor)-row[5:11]))])
            if np.max(errors) > 1e-8:
                raise AssertionError(f'{method} {side} {skew}: {errors}')
            rows.append(dict(method=method,particles=len(state.ids),cell='triclinic' if skew else 'orthorhombic',
                frames=steps+1,max_charge=float(errors[0]),max_position=float(errors[1]),
                max_velocity=float(errors[2]),max_total_potential_energy=float(errors[3]),
                max_force=float(errors[4]),max_pressure_tensor=float(errors[5])))
            if steps:
                checkpoint = args.out/f'{method}-restart.npz'
                save_checkpoint(checkpoint,frames[15])
                for actual,expected in zip(restart(checkpoint,steps=15,pressure=True),frames[15:]):
                    for name in ('positions','velocities','forces','charges'):
                        np.testing.assert_array_equal(getattr(actual,name),getattr(expected,name))
                    assert actual.potential_energy == expected.potential_energy
                rows[-1]['exact_restart'] = True
                initial_energy = frames[0].potential_energy+frames[0].kinetic_energy
                rows[-1]['max_energy_drift_per_particle'] = max(abs(f.potential_energy+f.kinetic_energy-initial_energy)
                    for f in frames)/len(state.ids)
    # Independent closed form, with the conservative atomic self energy.
    dimer = State([0,1],[1.,1.],[[0,0,0],[2,0,0]],[[0,0,0]]*2,types=[1,2])
    term = model('point')
    result = evaluate(dimer,[term])
    denominator = 60.+75.-1.
    analytic = dict(charge_error=abs(result.charges[0]-2/denominator),
                    energy_error=abs(result.energy+4/(2*denominator)))
    assert max(analytic.values()) < 1e-14
    timings = []
    for method in ('point','shielded'):
        state,term = system(8),model(method)
        samples = []
        for _ in range(3):
            start = perf_counter()
            result = evaluate(state,[term],virial=True)
            samples.append(perf_counter()-start)
        solution = term.solve(replace(state,charges=result.charges))
        timings.append(dict(method=method,particles=len(state.ids),samples_seconds=samples,
            median_seconds=median(samples),stationarity_residual=solution.residual,
            charge_sum=fsum(result.charges)))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),
        numpy=np.__version__,reference='LAMMPS 22 Jul 2025 Update 4',analytic=analytic,
        comparisons=rows,timings=timings),indent=2)+'\n')
    print(json.dumps(dict(comparisons=rows,analytic=analytic,timings=timings),indent=2))


if __name__ == '__main__':
    main()

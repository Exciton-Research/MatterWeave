"""Native spline-MEAM Ti and Ti-O forces, virials and trajectories versus LAMMPS."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import Cell,SplineMEAM,State,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.angular_metals import AMU_TO_EV_PS2_PER_A2,EV_PER_A3_TO_BAR
from benchmarks.native_physics import reference


def crystal(mixed=False,skew=False):
    rng = np.random.default_rng(514)
    sites = np.array([np.array([i,j,k])+b for i in range(4) for j in range(4) for k in range(4)
                      for b in (np.zeros(3),np.ones(3)*.5)])
    x = (sites+.15)*3.3+rng.uniform(-.025,.025,sites.shape)
    cell = Cell([13.2]*3,[.4,-.2,.3] if skew else [0.]*3)
    if skew:
        x = np.array([cell.cartesian(row/13.2) for row in x])
    types = np.ones(len(x),dtype=int)
    if mixed:
        types[13] = 2
    mass = np.where(types == 1,47.867,15.9994)*AMU_TO_EV_PS2_PER_A2
    v = rng.normal(0.,.2,x.shape)
    v -= (mass[:,None]*v).sum(axis=0)/mass.sum()
    return State(range(len(x)),mass,x,v,cell,types=types)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for name,filename,mixed,skew,steps in (('ti','Ti.meam.spline',False,False,12),
            ('ti-o','TiO.meam.spline',True,False,12),('ti-o-triclinic','TiO.meam.spline',True,True,0)):
        path = (args.potentials/filename).resolve()
        term = SplineMEAM.from_file(path,**(dict(element='Ti') if not mixed else {}))
        state = crystal(mixed,skew)
        commands = ['pair_style meam/spline',f'pair_coeff * * "{path}" '+('Ti O' if mixed else 'Ti'),
                    'mass 1 47.867']+(['mass 2 15.9994'] if mixed else [])
        with TemporaryDirectory() as tmp:
            thermo,atoms = reference(Path(tmp),args.lmp,state,{},commands,.0001,steps,units='metal')
        start = perf_counter()
        frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
            potentials=[term],steps=steps,dt=.0001,pressure=True))
        elapsed = perf_counter()-start
        errors = np.zeros(6)
        for frame,row,snapshot in zip(frames,thermo,atoms):
            errors = np.maximum(errors,[np.max(abs(frame.positions-snapshot[:,1:4])),
                np.max(abs(frame.velocities-snapshot[:,4:7])),np.max(abs(frame.forces-snapshot[:,7:10])),
                abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),
                np.max(abs(np.array(frame.pressure_tensor)-row[5:11]/EV_PER_A3_TO_BAR))])
        if max(errors[:3]) > 1e-6 or errors[3] > 1e-5 or errors[5] > 1e-7:
            raise AssertionError(f'{name}: {errors}')
        actual = evaluate(state,[term],virial=True)
        gradient_error = 0.
        for i,axis in ((0,0),(13,1),(63,2)):
            energy = []
            for sign in (-1,1):
                x = np.array(state.positions)
                x[i,axis] += sign*1e-6
                energy.append(evaluate(replace(state,positions=x),[term]).energy)
            gradient_error = max(gradient_error,abs(actual.forces[i][axis]+(energy[1]-energy[0])/2e-6))
        if gradient_error > 2e-6:
            raise AssertionError(f'{name} analytic force derivative: {gradient_error}')
        result = dict(case=name,particles=len(state.ids),frames=len(frames),max_position=float(errors[0]),
            max_velocity=float(errors[1]),max_force=float(errors[2]),max_energy=float(errors[3]),
            max_kinetic_energy=float(errors[4]),max_pressure_tensor=float(errors[5]),
            real_table_gradient_error=gradient_error,native_trajectory_seconds=elapsed)
        if steps:
            middle = steps//2
            checkpoint = args.out/f'{name}.npz'
            save_checkpoint(checkpoint,frames[middle])
            for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                assert a.potential_energy == b.potential_energy
                assert a.pressure_tensor == b.pressure_tensor
            result['exact_restart'] = True
        results.append(result)
        print(json.dumps(result),flush=True)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        lammps_reference='22 Jul 2025 Update 4',comparisons=results,
        potential_sha256={name:hashlib.sha256((args.potentials/name).read_bytes()).hexdigest()
                          for name in ('Ti.meam.spline','TiO.meam.spline')},
        conventions='Clamped cubic splines on actual knots, linear extrapolation, U(0) subtracted per species; explicit metal-unit conversions. Native supports nonuniform knots without a compile-time option.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

"""Exact constrained minima versus analytic solutions and source restraint limits."""

import argparse
from dataclasses import replace
import json
from math import dist,sqrt
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,MinimizationSettings,Rattle,minimize,read_lammps_dump
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.native_physics import write_data
from tests.test_constraint_minimization import dimer,fields


def source(args,state,force,stiffness,label):
    directory = args.out/label
    directory.mkdir(exist_ok=True)
    write_data(directory/'system.data',state,dict(bonds=[(0,1,1)]))
    f = ' '.join(f'{v:.17g}' for v in force)
    minus = ' '.join(f'{-v:.17g}' for v in force)
    lines = ['units lj','atom_style full','boundary f f f','read_data system.data',
        'pair_style zero 3.5','pair_coeff * *','bond_style harmonic','bond_coeff 1 0 1',
        'group first id 1','group second id 2',f'fix plus first addforce {f}',
        f'fix minus second addforce {minus}','fix_modify plus energy yes','fix_modify minus energy yes',
        f'fix geometry all rattle 1e-12 200 0 b 1 kbond {stiffness:.17g}',
        'min_style cg','min_modify dmax .05 line quadratic','thermo_style custom step pe f_geometry',
        'thermo_modify norm no format float %.17g','thermo 1000','minimize 0 1e-10 10000 100000',
        'print "FINAL $(pe:%.17g)"',
        'write_dump all custom final.dump id type mass xu yu zu modify sort id format float %.17g']
    (directory/'in.run').write_text('\n'.join(lines)+'\n')
    completed = subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=directory,capture_output=True,text=True,timeout=30)
    if completed.returncode:
        raise RuntimeError(completed.stdout[-4000:]+completed.stderr)
    (directory/'source-output.txt').write_text(completed.stdout)
    energies = [float(line.split()[1]) for line in completed.stdout.splitlines() if line.startswith('FINAL ')]
    if len(energies) != 1:
        raise AssertionError('missing final source energy')
    return read_lammps_dump(directory/'final.dump').state,energies[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    s = replace(dimer(),types=(1,2),cell=Cell((8.,)*3,periodic=(False,)*3))
    constraint = Rattle(((0,1,1.),),tolerance=1e-13)
    for i,force in enumerate(((.2,.4,.6),(-.3,.1,.4),(0.,0.,1.))):
        terms = fields(force)
        native = minimize(s,terms,MinimizationSettings(ftol=1e-10,maxiter=3000),constraints=constraint)
        magnitude = sqrt(sum(f*f for f in force))
        error = abs(native.evaluation.energy+magnitude)
        if not native.converged or error > 1e-12 or abs(dist(*native.state.positions)-1.) > 1e-13:
            raise AssertionError(('exact constrained minimum',native.reason,error))
        convergence = []
        reference_start = s
        for stiffness in (10.,100.,1000.,10000.):
            actual,energy = source(args,reference_start,force,stiffness,f'field-{i}-kbond-{stiffness}')
            reference_start = actual
            expected_length = 1+magnitude/(2*stiffness)
            expected_energy = -magnitude-magnitude*magnitude/(4*stiffness)
            length = dist(*actual.positions)
            direction = [(a-b)/length for a,b in zip(*actual.positions)]
            errors = [abs(length-expected_length),abs(energy-expected_energy),
                      max(abs(v-f/magnitude) for v,f in zip(direction,force))]
            if max(errors) > 2e-8:
                raise AssertionError(('source harmonic restraint minimum',force,stiffness,errors))
            convergence.append(dict(kbond=stiffness,source_length=length,source_energy=energy,
                analytic_length_error=errors[0],analytic_energy_error=errors[1],direction_error=errors[2],
                distance_from_exact_native_energy=abs(energy-native.evaluation.energy)))
        if any(convergence[j+1]['distance_from_exact_native_energy'] >
               .11*convergence[j]['distance_from_exact_native_energy'] for j in range(3)):
            raise AssertionError('source restraints must approach the exact constrained energy as 1/kbond')
        state = native.state
        frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
            potentials=terms,constraints=constraint,dt=.0001,steps=6,pressure=True))
        path = args.out/f'field-{i}.npz'
        save_checkpoint(path,frames[2])
        actual = list(restart(path,steps=4,pressure=True))
        if len(actual) != 5:
            raise AssertionError('continuation count')
        for a,b in zip(actual,frames[2:]):
            for name in ('positions','velocities','forces','constraint_forces'):
                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
            if a.pressure_tensor != b.pressure_tensor:
                raise AssertionError('restart pressure')
        record = dict(force=force,native_energy=native.evaluation.energy,analytic_energy_error=error,
            projected_force_norm=native.force_norm,iterations=native.iterations,exact_restart=True,
            source_restraint_limit=convergence)
        records.append(record)
        print(json.dumps(record),flush=True)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, RIGID',
        conventions='Native projects forces/search directions and retracts trial positions to exact distances. '
          'Source fix rattle replaces constraints by K*(r-d)^2 during minimization; '
          'successive source stiffness controls start from the preceding source minimum. '
          'Both have independent analytic dimer solutions; source r=d+|F|/(2K), E=-|F|d-|F|^2/(4K), '
          'approaching the native E=-|F|d as K grows. This is an explicit limit comparison, '
          'not a claim that finite-restraint source and exact-constraint native trajectories are identical.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

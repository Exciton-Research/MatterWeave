"""Real nickel and Al-Cu ADP comparisons, energy gradients and restart checks."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import ADP, Cell, EAM, State, evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart, save_checkpoint
from benchmarks.native_physics import reference


# Exact constants used by the matched LAMMPS metal-unit implementation.
AMU_TO_EV_PS2_PER_A2 = 1.0364269e-4
EV_PER_A3_TO_BAR = 1.6021765e6


def crystal(term, lattice, *, skew=False, mixed=False):
    rng = np.random.default_rng(942)
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    sites = np.array([np.array([i,j,k])+b for i in range(4) for j in range(4) for k in range(4) for b in basis])
    x = (sites+.15)*lattice+rng.uniform(-.055,.055,sites.shape)
    types = np.ones(len(x),dtype=int)
    if mixed:
        types[rng.random(len(x)) < .3] = 2
    masses = {label:term.masses[term.elements.index(element)]*AMU_TO_EV_PS2_PER_A2
              for label,element in term.type_elements}
    cell = Cell([4*lattice]*3,[.6,-.3,.4] if skew else [0.]*3)
    if skew:
        x = np.array([cell.cartesian(row/(4*lattice)) for row in x])
    v = rng.normal(0.,.5,x.shape)
    mass = np.array([masses[t] for t in types])
    v -= (mass[:,None]*v).sum(axis=0)/mass.sum()
    return State(range(len(x)),mass,x,v,cell,types=types)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cases = [('nickel','Ni.adp',[(1,'Ni')],3.52,False,False,30),
             ('al-cu','AlCu.adp',[(1,'Al'),(2,'Cu')],4.05,False,True,30),
             ('al-cu-triclinic','AlCu.adp',[(1,'Al'),(2,'Cu')],4.05,True,True,0),
             ('aluminum','AlCu.adp',[(1,'Al')],4.05,False,False,0),
             ('copper','AlCu.adp',[(1,'Cu')],3.615,False,False,0)]
    results = []
    for name,filename,mapping,lattice,skew,mixed,steps in cases:
        path = (args.potentials/filename).resolve()
        term = ADP.from_file(path,type_elements=mapping)
        state = crystal(term,lattice,skew=skew,mixed=mixed)
        commands = ['pair_style adp',f'pair_coeff * * "{path}" '+ ' '.join(element for _,element in mapping)]
        commands += [f'mass {label} {term.masses[term.elements.index(element)]:.17g}' for label,element in mapping]
        with TemporaryDirectory() as tmp:
            thermo,snapshots = reference(Path(tmp),args.lmp,state,{},commands,.0002,steps,units='metal')
        start = perf_counter()
        frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
            types=state.types,potentials=[term],dt=.0002,steps=steps,pressure=True))
        elapsed = perf_counter()-start
        maximum = np.zeros(6)
        for frame,row,atoms in zip(frames,thermo,snapshots):
            maximum = np.maximum(maximum,[np.max(abs(frame.positions-atoms[:,1:4])),
                np.max(abs(frame.velocities-atoms[:,4:7])),np.max(abs(frame.forces-atoms[:,7:10])),
                abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),
                np.max(abs(np.array(frame.pressure_tensor)-row[5:11]/EV_PER_A3_TO_BAR))])
        if np.max(maximum) > 2e-8:
            raise AssertionError(f'{name}: {maximum}')
        base = EAM(term.elements,term.embedding,term.density,term.pair,term.drho,term.dr,term.cutoff,
                   type_elements=mapping,masses=term.masses)
        row = dict(case=name,particles=len(state.ids),frames=len(frames),max_position=float(maximum[0]),
            max_velocity=float(maximum[1]),max_force=float(maximum[2]),max_energy=float(maximum[3]),
            max_kinetic_energy=float(maximum[4]),max_pressure_tensor=float(maximum[5]),
            angular_energy=frames[0].potential_energy-evaluate(state,[base]).energy,
            native_trajectory_seconds=elapsed)
        if steps:
            checkpoint = args.out/f'{name}-restart.npz'
            save_checkpoint(checkpoint,frames[15])
            for actual,expected in zip(restart(checkpoint,steps=15,pressure=True),frames[15:]):
                for field in ('positions','velocities','forces'):
                    np.testing.assert_array_equal(getattr(actual,field),getattr(expected,field))
                assert actual.potential_energy == expected.potential_energy
                assert actual.pressure_tensor == expected.pressure_tensor
            row['exact_restart'] = True
            initial = frames[0].potential_energy+frames[0].kinetic_energy
            row['max_energy_drift_per_particle'] = max(abs(f.potential_energy+f.kinetic_energy-initial)
                for f in frames)/len(state.ids)
        # Differentiate the real imported potential at perturbed environments.
        actual = evaluate(state,[term],virial=True)
        gradient_error = 0.
        for i,axis in ((0,0),(17,1),(111,2)):
            energy = []
            for sign in (-1,1):
                x = np.array(state.positions)
                x[i,axis] += sign*1e-6
                energy.append(evaluate(replace(state,positions=x),[term]).energy)
            gradient_error = max(gradient_error,abs(actual.forces[i][axis]+(energy[1]-energy[0])/2e-6))
        if gradient_error > 2e-6:
            raise AssertionError(f'{name} energy derivative: {gradient_error}')
        row['real_table_gradient_error'] = gradient_error
        samples = []
        for _ in range(3):
            start = perf_counter()
            evaluate(state,[term],virial=True)
            samples.append(perf_counter()-start)
        row['evaluation_seconds'] = samples
        row['median_evaluation_seconds'] = median(samples)
        results.append(row)
        print(json.dumps(row),flush=True)
    # Independent closed form for constant u and w, with every EAM table zero.
    n,u,w,r = 41,.3,.2,1.37
    term = ADP(['X'],[[0.]*5],[[0.]*n],[[0.]*n],[[u]*n],[[w]*n],1.,.1,3.)
    dimer = State([0,1],[1.,1.],[[0,0,0],[r,0,0]],[[0,0,0]]*2)
    result = evaluate(dimer,[term])
    analytic = dict(energy_error=abs(result.energy-(u*u*r*r+2*w*w*r**4/3)),
                    force_error=abs(result.forces[1][0]+2*u*u*r+8*w*w*r**3/3))
    assert max(analytic.values()) < 1e-14
    version = subprocess.run([args.lmp,'-h'],capture_output=True,text=True,check=True,timeout=30).stdout
    version = next(line.strip() for line in version.splitlines() if 'Simulator -' in line)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        lammps_version=version,platform=platform.platform(),analytic=analytic,cases=results,
        potential_sha256={name:hashlib.sha256((args.potentials/name).read_bytes()).hexdigest()
                          for name in ('Ni.adp','AlCu.adp')},
        units=dict(length='Angstrom',time='ps',energy='eV',force='eV/Angstrom',pressure='eV/Angstrom^3',
                   amu_to_native_mass=AMU_TO_EV_PS2_PER_A2)),indent=2)+'\n')


if __name__ == '__main__':
    main()

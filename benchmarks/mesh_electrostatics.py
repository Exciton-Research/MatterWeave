"""Native PPPM convergence, LAMMPS agreement, dynamics and measured throughput."""

import argparse
import csv
from dataclasses import replace
import json
from math import ceil,sqrt
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import Cell,Ewald,LennardJones,PPPM,State,evaluate,pressure_tensor
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference


def system(side,skew=False):
    rng = np.random.default_rng(42)
    sites = np.array([(i,j,k) for i in range(side) for j in range(side) for k in range(side)])
    positions = (sites+.25)*1.8+rng.uniform(-.12,.12,sites.shape)
    charges = (-1.)**sites.sum(axis=1)
    cell = Cell([side*1.8]*3,[.5,-.3,.4] if skew else [0]*3)
    velocity = rng.normal(0,.08,positions.shape)
    velocity -= velocity.mean(axis=0)
    return State(range(len(sites)),[1.]*len(sites),positions,velocity,cell,charges=charges)


def commands(model,side,lj=False):
    kmax = ceil(1.9*model.alpha*side*1.8)
    return ([f'pair_style lj/cut/coul/long 2.5 {model.cutoff}','pair_coeff * * .2 1'] if lj else
            [f'pair_style coul/long {model.cutoff}','pair_coeff * *'])+[
        'pair_modify shift yes','kspace_style ewald 1e-12',
        f'kspace_modify gewald {model.alpha} kmax/ewald {kmax} {kmax} {kmax}']


def measured(system,model,repeats):
    start = perf_counter()
    result = evaluate(system,[model],virial=True)
    cold = perf_counter()-start
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        evaluate(system,[model],virial=True)
        samples.append(perf_counter()-start)
    return result,cold,samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    args.out.mkdir(parents=True,exist_ok=True)
    timing_rows = []
    with (args.out/'accuracy.csv').open('w') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['particles','cell','mesh','order','differentiation','max_energy',
                         'max_force','max_pressure_tensor'])
        for side,skew in ((4,False),(4,True),(8,False),(16,False)):
            initial = system(side,skew)
            baseline = PPPM(cutoff=3.5,alpha=.65,mesh=[side*6]*3)
            with TemporaryDirectory() as tmp:
                thermo,atoms = reference(Path(tmp),args.lmp,initial,{},commands(baseline,side),.002,0)
            variants = [(side*6,6,'analytic'),(side*8,6,'analytic'),(side*8,6,'ik'),(side*8,8,'analytic')]
            for mesh,order,differentiation in variants:
                model = replace(baseline,mesh=[mesh]*3,order=order,differentiation=differentiation)
                result,cold,samples = measured(initial,model,args.repeats)
                errors = [abs(result.energy-thermo[0,1]),
                          np.max(abs(np.array(result.forces)-atoms[0][:,7:10])),
                          np.max(abs(np.array(pressure_tensor(initial,result))-thermo[0,5:11]))]
                # Fixed absolute gates reflect explicit mesh truncation, not
                # a claim of automatic accuracy selection.
                if errors[0]/len(initial.ids) > 1e-5 or errors[1] > 2e-5 or errors[2] > 1e-6:
                    raise AssertionError(f'PPPM accuracy: {side}, {skew}, {mesh}, {order}: {errors}')
                writer.writerow([len(initial.ids),'triclinic' if skew else 'orthorhombic',mesh,order,
                                 differentiation,*errors])
                timing_rows.append(dict(particles=len(initial.ids),cell='triclinic' if skew else 'orthorhombic',
                    solver='pppm',mesh=mesh,order=order,differentiation=differentiation,
                    cold_seconds=cold,samples_seconds=samples,median_seconds=median(samples)))
                stream.flush()
            if not skew and side <= 8:
                direct = Ewald(cutoff=3.5,alpha=.65,kmax=ceil(1.9*.65*side*1.8))
                result,cold,samples = measured(initial,direct,args.repeats)
                timing_rows.append(dict(particles=len(initial.ids),cell='orthorhombic',solver='direct_ewald',
                    kmax=direct.kmax,cold_seconds=cold,samples_seconds=samples,median_seconds=median(samples)))

    initial = system(4)
    mesh = PPPM(cutoff=3.5,alpha=.65,mesh=[32]*3,order=8)
    lj = LennardJones(epsilon=.2)
    with TemporaryDirectory() as tmp:
        thermo,atoms = reference(Path(tmp),args.lmp,initial,{},commands(mesh,4,lj=True),.002,30)
    maximum = np.zeros(5)
    count = 0
    for frame,row,particles in zip(periodic_md(initial.positions,initial.velocities,initial.cell,
        charges=initial.charges,model=lj,potentials=[mesh],dt=.002,steps=30,pressure=True),thermo,atoms):
        count += 1
        maximum = np.maximum(maximum,[np.max(abs(frame.positions-particles[:,1:4])),
            np.max(abs(frame.velocities-particles[:,4:7])),np.max(abs(frame.forces-particles[:,7:10])),
            abs(frame.potential_energy-row[1]),np.max(abs(np.array(frame.pressure_tensor)-row[5:11]))])
    if count != 31 or maximum[2] > 2e-6 or maximum[3] > 1e-5:
        raise AssertionError(f'PPPM trajectory: {maximum}')
    conservation = []
    for dt,steps in ((.004,100),(.002,200)):
        values = [f.potential_energy+f.kinetic_energy for f in periodic_md(initial.positions,initial.velocities,
            initial.cell,charges=initial.charges,model=replace(lj,cutoff_mode='force_shift'),
            potentials=[replace(mesh,alpha=1.2,mesh=[48]*3)],
            dt=dt,steps=steps)]
        conservation.append(dict(dt=dt,steps=steps,max_energy_drift=max(abs(v-values[0]) for v in values)))
    if conservation[1]['max_energy_drift'] > conservation[0]['max_energy_drift']/3.5:
        raise AssertionError('PPPM NVE timestep convergence failed')
    crystal = State([0,1],[1,1],[[0,0,0],[1,1,1]],[[0,0,0]]*2,Cell([2]*3),charges=[1,-1])
    value = evaluate(crystal,[PPPM(cutoff=1,alpha=3,mesh=[64]*3,order=8)]).energy
    analytic_error = abs(value+1.76267477307099/sqrt(3))
    if analytic_error > 1e-9:
        raise AssertionError('PPPM Madelung check failed')
    (args.out/'timings.json').write_text(json.dumps(timing_rows,indent=2)+'\n')
    (args.out/'dynamics.json').write_text(json.dumps(dict(particles=64,frames=31,
        max_position=maximum[0],max_velocity=maximum[1],max_force=maximum[2],max_energy=maximum[3],
        max_pressure=maximum[4],conservation=conservation,
        conservation_settings=dict(alpha=1.2,cutoff=3.5,mesh=[48]*3,order=8,lj_cutoff_mode='force_shift'),
        madelung_error=analytic_error),indent=2)+'\n')
    (args.out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),
        numpy=np.__version__,platform=platform.platform(),lammps=args.lmp,repeats=args.repeats,
        notes='Single process, one FFT/BLAS thread. Timings include full energy/force/virial evaluation. '
              'Warm measurements reuse fixed-cell spectra and real-space neighbor candidates. '
              'LAMMPS supplies fully converged direct Ewald references, not timing baselines.'),indent=2)+'\n')
    print(f'PPPM accuracy, dynamics, analytic and throughput checks passed: {args.out}')


if __name__ == '__main__':
    main()

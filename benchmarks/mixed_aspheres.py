"""Point/ellipsoid solvent branches against unchanged source and analytic limits."""

import argparse
from dataclasses import replace
import json
from math import pi
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,GayBerne,NoseHoover,PeriodicImages,RESquared,State,TriclinicNPT,evaluate,read_lammps_data
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.ellipsoids import reference,write_data,mixed_reference_defect
from tests.test_mixed_aspheres import system,models


def continuation(path,frames):
    middle = (len(frames)-1)//2
    save_checkpoint(path,frames[middle])
    actual = list(restart(path,steps=len(frames)-1-middle,pressure=True))
    if len(actual) != len(frames)-middle:
        raise AssertionError('mixed continuation count')
    for a,b in zip(actual,frames[middle:]):
        for field in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor != b.pressure_tensor or a.extended_energy != b.extended_energy or a.settings.cell != b.settings.cell:
            raise AssertionError('mixed continuation thermodynamics')


def compare(args,name,s,p,images=False):
    native = PeriodicImages(p) if images else p
    dt,steps = .0001,10
    with TemporaryDirectory() as tmp:
        rows,atoms,cells = reference(Path(tmp),args.lmp,s,p,dt,steps,return_cells=True)
        imported = read_lammps_data(Path(tmp)/'system.data').state
    import_error = abs(evaluate(imported,[native]).energy-evaluate(s,[native]).energy)
    if import_error > 3e-13:
        raise AssertionError(('mixed data functional',name,import_error))
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
        potentials=[native],dt=dt,steps=steps,pressure=True))
    raw,same = np.zeros(7),np.zeros(4)
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        raw = np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
            np.max(abs(f.torques-a[:,17:20])),abs(f.potential_energy-row[1]),
            abs(f.translational_kinetic_energy-row[2]),abs(f.rotational_kinetic_energy-row[3]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
        orientations = tuple(tuple(q) if any(axes) else (1.,0.,0.,0.) for q,axes in zip(a[:,10:14],s.semiaxes))
        snapshot = replace(s,positions=a[:,1:4],velocities=a[:,4:7],quaternions=orientations,cell=cell,
            angular_momenta=a[:,14:17])
        actual = evaluate(snapshot,[native],virial=True)
        kinetic = np.asarray([sum(m*v[i]*v[j] for m,v in zip(s.masses,snapshot.velocities))
            for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
        same = np.maximum(same,[abs(actual.energy-row[1]),np.max(abs(np.asarray(actual.forces)-a[:,7:10])),
            np.max(abs(np.asarray(actual.torques)-a[:,17:20])),
            np.max(abs((np.asarray(actual.virial)+kinetic)/cell.volume-row[5:11]))])
    if max(same) > 3e-12 or max(raw) > 2e-6:
        raise AssertionError(('mixed source',name,raw,same))
    continuation(args.out/(name+'.npz'),frames)
    record = dict(case=name,particles=len(s.ids),point_particles=sum(not any(row) for row in s.semiaxes),
        frames=len(frames),exact_restart=True,import_energy_difference=import_error,
        **dict(zip(('raw_position','raw_force','raw_torque','raw_energy','raw_translational_kinetic','raw_rotational_kinetic','raw_pressure'),map(float,raw))),
        **dict(zip(('same_energy','same_force','same_torque','same_pressure'),map(float,same))))
    print(json.dumps(record),flush=True)
    return record


def analytic():
    results = []
    for r in (1.1,1.8,2.6):
        s = State((0,1),(1.,2.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,
            types=(1,2),semiaxes=((.5,)*3,(0.,)*3))
        p = RESquared(((1,1,2.,.3,4.),(1,2,1.5,.3,4.),(2,2,.2,.6,4.)),((1,1.,1.,1.),(2,7.,5.,9.)))
        a,h,sigma = .5,r-.65,.3
        energy = sum(3*sigma**3*b**3/(4*pi*h**3)*1.5/m*(sigma/h)**n*(1+o*sigma/h)*a**3/(a+h/b)**3
            for m,n,o,b in ((-36.,0,3.,2.),(2025.,6,45/56,60**(1/3))))
        error = abs(evaluate(s,[p]).energy-energy)
        if error > 3e-17:
            raise AssertionError(('analytic integrated sphere/point',r,error))
        results.append(dict(separation=r,energy_error=error))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,refinements = [],[]
    s = system()
    order = (1,0,2)
    reversed_state = State(range(3),tuple(s.masses[i] for i in order),tuple(s.positions[i] for i in order),
        tuple(s.velocities[i] for i in order),s.cell,types=tuple(s.types[i] for i in order),
        semiaxes=tuple(s.semiaxes[i] for i in order),quaternions=tuple(s.quaternions[i] for i in order),
        angular_momenta=tuple(s.angular_momenta[i] for i in order))
    for p in models():
        prefix = 're2' if isinstance(p,RESquared) else 'gb'
        trajectory = replace(p,mu=1.) if isinstance(p,GayBerne) else p
        point_pair = State((0,1),(1.,1.),((2.,2.,2.),(3.4,2.2,2.1)),((.01,.02,.03),(-.01,-.02,-.03)),
            s.cell,semiaxes=((0.,)*3,)*2)
        cls = type(p)
        pair = cls(((1,1,.2,.6,4.),),((1,1.,1.,1.),))
        single = State((0,),(1.,),((.3,.4,.5),),((.01,.02,.03),),Cell((3.2,3.4,3.6),(.1,.2,-.1)),semiaxes=((0.,)*3,))
        cases = [('mixed',s,trajectory,False),('reversed',reversed_state,trajectory,False),
            ('finite-sphere',replace(s,semiaxes=((.5,)*3,*s.semiaxes[1:])),trajectory,False),
            ('mixed-images',replace(s,cell=Cell((5.5,6.,6.5),(.2,.1,-.1))),trajectory,True),
            ('point-lj',point_pair,pair,False),('shifted-point-lj',point_pair,replace(pair,cutoff_mode='energy_shift'),False),
            ('point-self-images',single,pair,True)]
        for name,state,potential,images in cases:
            records.append(compare(args,prefix+'-'+name,state,potential,images))
        for mode,kwargs in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=TriclinicNPT(.1,.001,.3,1.)))):
            drift = []
            for dt in (.002,.001,.0005):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[p],dt=dt,steps=round(.04/dt),pressure=True,**kwargs))
                energies = [f.extended_energy if kwargs else f.potential_energy+f.kinetic_energy for f in frames]
                drift.append(max(abs(e-energies[0]) for e in energies))
            if min(drift[i]/drift[i+1] for i in range(2)) < 3.7:
                raise AssertionError(('mixed energy refinement',prefix,mode,drift))
            continuation(args.out/(prefix+'-refinement-'+mode+'.npz'),frames)
            refinements.append(dict(case=prefix+'-'+mode,timesteps=[.002,.001,.0005],duration=.04,
                energy_drift=drift,mechanical_dof=12,exact_restart=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, ASPHERE, serial',
        comparisons=records,analytic_integrated_sphere_solvent=analytic(),energy_refinement=refinements,
        source_mixed_torque_check=mixed_reference_defect(args,system(),models()[1]),
        conventions='Zero-shape points have no spin or rotational temperature DOF. Source NVE uses disjoint '
          'nve/asphere and ordinary nve groups. Native global mixed NVT/NPT uses 3N+3N_body DOF, checked '
          'through extended energy refinement. Source and native free rotor splittings differ; same-state '
          'forces, torques and conservative pressure are separated from trajectory errors. '
          'Gay-Berne mixed source trajectories use mu=1 because the source mixed torque omits the mu-dependent '
          'well derivative factor; a separate mu=2 check differentiates the unchanged source energy. '
          'Gay-Berne zero-shape mixed contact uses source unit-radius solvent convention. RE2 uses the '
          'integrated point-solvent limit and enlarged axes. Solvent-solvent pairs use LJ.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

"""Integrated RE-squared bodies versus unchanged source forces and dynamics."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,NoseHoover,PeriodicImages,RESquared,TriclinicNPT,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.ellipsoids import reference
from tests.test_resquared import system,model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    s,p = system(),model()
    mono = replace(s,types=(1,1),semiaxes=(s.semiaxes[0],)*2)
    one = replace(s,ids=(0,),types=(1,),masses=(1.,),charges=(0.,),positions=(s.positions[0],),velocities=(s.velocities[0],),
                  semiaxes=(s.semiaxes[0],),quaternions=(s.quaternions[0],),angular_momenta=(s.angular_momenta[0],),
                  cell=Cell((3.5,4.,4.5),(.2,.1,.15)))
    cases = [('triaxial',s,p,False),
             ('spherical',replace(s,semiaxes=((.5,)*3,)*2),replace(p,well_depths=((1,1.,1.,1.),(2,1.,1.,1.))),False),
             ('monotype',mono,RESquared((p.coefficients[0],),(p.well_depths[0],)),False),
             ('primitive',replace(s,cell=one.cell),p,True),
             ('self',one,RESquared((p.coefficients[0],),(p.well_depths[0],)),True)]
    records = []
    for label,state,pair,images in cases:
        wrapped = PeriodicImages(pair) if images else pair
        for bath in ('nve','nvt','npt'):
            kwargs = (dict(nvt=NoseHoover(.1,.3)) if bath == 'nvt' else
                      dict(npt=TriclinicNPT(.1,.00001,.3,1.,mtk=False)) if bath == 'npt' else {})
            with TemporaryDirectory() as tmp:
                rows,atoms,cells = reference(Path(tmp),args.lmp,state,pair,.0001,8,return_cells=True,**kwargs)
            frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
                semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
                potentials=[wrapped],dt=.0001,steps=8,pressure=True,**kwargs))
            raw,same = np.zeros(5),np.zeros(3)
            for f,row,a,cell in zip(frames,rows,atoms,cells):
                raw = np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
                    abs(f.potential_energy-row[1]),np.max(abs(f.torques-a[:,17:20])),
                    np.max(abs(np.array(f.pressure_tensor)-row[5:11]))])
                snapshot = replace(state,positions=a[:,1:4],quaternions=a[:,10:14],cell=cell)
                result = evaluate(snapshot,[wrapped],virial=True)
                same = np.maximum(same,[abs(result.energy-row[1]),np.max(abs(np.array(result.forces)-a[:,7:10])),
                                        np.max(abs(np.array(result.torques)-a[:,17:20]))])
            if max(raw) > 2e-7 or max(same) > 2e-12:
                raise AssertionError((label,bath,raw,same))
            name = label+'-'+bath
            path = args.out/(name+'.npz')
            save_checkpoint(path,frames[3])
            actual = list(restart(path,steps=5,pressure=True))
            if len(actual) != 6:
                raise AssertionError('continuation count')
            for a,b in zip(actual,frames[3:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                    np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor != b.pressure_tensor:
                    raise AssertionError('restart pressure')
            record = dict(case=name,particles=len(state.ids),frames=len(frames),exact_restart=True,
                **dict(zip(('raw_position','raw_force','raw_energy','raw_torque','raw_pressure'),map(float,raw))),
                same_state_energy_force_torque=same.tolist())
            records.append(record)
            print(json.dumps(record),flush=True)
    # Analytic integrated equal-sphere energy, distinct from point LJ.
    state = replace(mono,semiaxes=((.5,)*3,)*2,positions=((0.,0.,0.),(1.5,0.,0.)),cell=None)
    pair = RESquared(((1,1,10.,.3,5.),),((1,1.,1.,1.),))
    result = evaluate(state,[pair],virial=True)
    a,h,sigma = .5,.5,.3
    expected = sum(10/m*(sigma/h)**n*(1+o*sigma/h)*a**6/(a+h/b)**6
                   for m,n,o,b in ((-36.,0,3.,2.),(2025.,6,45/56,60**(1/3))))
    error = abs(result.energy-expected)
    if error > 2e-17:
        raise AssertionError(('analytic integrated spheres',error))
    refinement = []
    state,pair = system(),model()
    for mode,extra in (('nve',{}),('npt',dict(npt=TriclinicNPT(.1,.00001,.3,1.)))):
        drift = []
        for dt in (.004,.002,.001):
            frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
                semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
                potentials=[pair],dt=dt,steps=round(.1/dt),**extra))
            energy = (lambda f:f.extended_energy) if extra else (lambda f:f.potential_energy+f.kinetic_energy)
            first = energy(frames[0])
            drift.append(max(abs(energy(f)-first) for f in frames))
        if min(drift[i]/drift[i+1] for i in range(2)) < 3.8:
            raise AssertionError(('RE-squared conserved energy convergence',mode,drift))
        refinement.append(dict(mode=mode,timesteps=[.004,.002,.001],energy_drift=drift))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,analytic_sphere_energy_error=error,energy_refinement=refinement,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, ASPHERE',
        conventions='Source pair_style resquared integrated ellipsoid branch, explicit complete pair coefficients. '
          'All axes are positive, including integrated spherical bodies; zero-size LJ solvent is a separate State extension. '
          'Raw trajectories retain different rigid-rotor and shear splittings; same-state force/energy/torque is checked separately. '
          'Native inverse-shape, well, contact and determinant expressions use analytic reverse chain rules, not finite differences.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

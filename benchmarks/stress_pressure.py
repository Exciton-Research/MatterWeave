"""Nonhydrostatic normal/shear loading versus LAMMPS, with strain-work checks."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,LennardJones,StressNPT
from matterweave.array_md import periodic_md
from benchmarks.anisotropic_pressure import fluid
from benchmarks.triclinic_pressure import compare,tilted


def analytic():
    x,v = np.array([[.3,.4,.1],[2.,1.,1.]]),np.array([[.1,1.,.7],[-.4,.1,-1.]])
    cell = Cell([6.,7.,8.],[.5,-.3,.4])
    settings = StressNPT(1.,.001,.3,1.,deviatoric=(.002,-.001,-.001,.001,-.002,.0005))
    xx,yy,zz,xy,xz,yz = settings.deviatoric
    target = np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])+np.eye(3)*settings.pressure
    kinetic = v.T @ (np.array([1.,2.])[:,None]*v)
    expected = np.triu(kinetic-cell.volume*target+np.eye(3)*kinetic.trace()/6)/3
    inverse = np.linalg.inv(np.array(cell.vectors).T)
    errors = []
    for dt in (.001,.0005):
        last = list(periodic_md(x,v,cell,npt=settings,masses=[1.,2.],dt=dt,steps=1))[-1]
        actual = 2*(np.array(last.settings.cell.vectors).T @ inverse-np.eye(3))/dt**2
        errors.append(float(np.max(abs(actual-expected))))
    if errors[1] > errors[0]/3 or errors[1] > 2e-6:
        raise AssertionError(f'ideal-gas full stress acceleration: {errors}')
    return dict(timesteps=[.001,.0005],max_acceleration_errors=errors,expected=expected.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state,term = tilted(fluid(),(.6,-.4,.3)),LennardJones(epsilon=.3,cutoff_mode='force_shift')
    settings = StressNPT(.8,.05,.3,1.,deviatoric=(.02,-.01,-.01,.003,-.002,.004))
    commands = ['pair_style lj/smooth/linear 2.5','pair_coeff * * .3 1']
    results = [compare(args,'stress',state,term,settings,commands)]
    results.append(compare(args,'stress-refined',state,term,settings,commands,dt=.001,steps=160))
    results.append(compare(args,'stress-chains',state,term,
        replace(settings,tchain=3,pchain=3,tloop=2,ploop=2),commands))
    results.append(compare(args,'stress-ramp',state,term,
        replace(settings,final_temperature=1.1,final_pressure=.03,ramp_steps=80,tchain=3,pchain=3),commands))
    results.append(compare(args,'stress-reset',state,term,replace(settings,reference_reset_steps=17),commands))
    if results[1]['max_box_tilt'] > .6*results[0]['max_box_tilt']:
        raise AssertionError('reference trajectory differences must shrink with timestep')
    if results[1]['max_extended_energy_drift_per_particle'] > .3*results[0]['max_extended_energy_drift_per_particle']:
        raise AssertionError('native strain-work extended energy must converge at second order')
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=results,analytic_ideal_gas=analytic(),
        conventions='Fixed or periodically reset reference-cell deviatoric work; all six cell components; fixedpoint 0 0 0; flip no; full 3N temperature.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

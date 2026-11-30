"""Selected shear generators against source pressure dynamics and analytic work."""

import argparse
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,LennardJones,State,StressNPT,TriclinicNPT
from matterweave.array_md import periodic_md
from benchmarks.triclinic_pressure import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state = State((0,1),(1.,2.),((.3,.4,.1),(2.,1.,1.)),((.1,1.,.7),(-.4,.1,-1.)),Cell((6.,7.,8.)),types=(1,2))
    term = LennardJones(epsilon=.3,cutoff_mode='force_shift')
    commands = ['change_box all triclinic','pair_style lj/smooth/linear 2.5','pair_coeff * * .3 1']
    results,analytic = [],[]
    for n in range(4):
        for axes in combinations(('xy','xz','yz'),n):
            name = '-'.join(axes) or 'none'
            for mode in (TriclinicNPT,StressNPT):
                settings = mode(1.,.001,.3,1.,shear_axes=axes,tchain=3,pchain=3)
                if mode is StressNPT:
                    dev = (.00002,-.00001,-.00001,.00001,-.00002,.00001)
                    settings = replace(settings,deviatoric=dev)
                for dt in (.001,.0005):
                    results.append(compare(args,f'{mode.__name__}-{name}-{dt}',state,term,settings,commands,
                                           dt=dt,steps=round(.02/dt)))
                if results[-1]['max_box_tilt'] > .65*results[-2]['max_box_tilt']+2e-15:
                    raise AssertionError(('source shear timestep refinement',name))
            # Independent ideal-gas acceleration at the initially diagonal cell.
            settings = TriclinicNPT(1.,.001,.3,1.,shear_axes=axes)
            m,v = np.array(state.masses),np.array(state.velocities)
            expected = np.array([(m*v[:,a]*v[:,b]).sum()/3 if key in axes else 0.
                                 for key,(a,b) in zip(('xy','xz','yz'),((0,1),(0,2),(1,2)))])
            errors = []
            for dt in (.001,.0005):
                f = list(periodic_md(state.positions,v,state.cell,masses=m,npt=settings,dt=dt,steps=1))[-1]
                measured = 2*np.array(f.settings.cell.tilts)/(np.array(state.cell.lengths)[[1,2,2]]*dt**2)
                errors.append(float(np.max(abs(measured-expected))))
            if errors[1] > 2e-6 or (np.any(expected) and errors[1] > errors[0]/3):
                raise AssertionError(('analytic shear acceleration',axes,errors))
            analytic.append(dict(shear_axes=axes,expected_acceleration=expected.tolist(),errors=errors))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=results,analytic_ideal_gas=analytic,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026',
        conventions='All normal axes independent; selected shear generators; fixedpoint 0 0 0; '
          'source scalexy/scalexz/scaleyz no; no flips; full translational temperature. '
          'Native affine cell flow retains inactive-tilt advection and shear cross terms; '
          'source skips inactive tilt updates, so raw finite-step trajectories differ. '
          'Comparisons start from zero tilts; both timestep refinement and same-state forces/work are checked.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

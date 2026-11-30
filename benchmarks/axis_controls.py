"""Axis-specific pressure/damping: matched source equations and reference work."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import AxisNPT
from matterweave.array_md import periodic_md
from benchmarks.axis_pressure import combinations_of_axes,compare,system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    for axes,couple in combinations_of_axes():
        base = AxisNPT(.2,.001,.2,.7,axes=axes,couple=couple,mtk=False)
        for ramp in (False,True):
            controls = []
            for n,group in enumerate(base._groups):
                target = .001+n*.0007
                for i in group:
                    controls.append(('xyz'[i],target,target+.0003 if ramp else target,1.+n*.2))
            control = replace(base,axis_controls=controls,ramp_steps=12 if ramp else None)
            label = ''.join(axes)+'-'+couple+('-ramp' if ramp else '-constant')
            records.append(compare(label,system(),control,args.lmp,args.out))
    for axes,periodic in ((('x',),(True,False,False)),(('x','y'),(True,True,False))):
        controls = tuple((a,.001+i*.0007,.001+i*.0007,1.+i*.2) for i,a in enumerate(axes))
        control = AxisNPT(.2,.001,.2,.7,axes=axes,mtk=False,axis_controls=controls,
                          tchain=3,pchain=2,tloop=2,ploop=2)
        records.append(compare('partial-periodic-chains-'+''.join(axes),system(periodic),control,args.lmp,args.out))
    conservation = []
    s = system()
    for mtk in (False,True):
        for axes in (('x','y'),('x','y','z')):
            controls = tuple((a,.001+i*.0007,.001+i*.0007,1.+i*.2) for i,a in enumerate(axes))
            p = AxisNPT(.2,.001,.2,.7,axes=axes,mtk=mtk,axis_controls=controls,tchain=3,pchain=2)
            errors = []
            for dt in (.004,.002,.001):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,npt=p,dt=dt,steps=round(.04/dt)))
                errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
            if min(errors[i]/errors[i+1] for i in range(2)) < 3.7:
                raise AssertionError(('axis energy convergence',axes,mtk,errors))
            conservation.append(dict(axes=axes,mtk=mtk,timesteps=(.004,.002,.001),extended_energy_drifts=errors))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,
        energy_convergence=conservation,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial base NPT',
        conventions='All fourteen selection/coupling choices have matched-source constant and ramped controls. '
            'Independent axes can have different targets and damping; coupled axes share both. '
            'Source comparisons disable MTK because of the documented partial-axis MTK convention. '
            'Both engines use a hydrostatic mean plus reference-cell deviatoric work, individual piston '
            'masses and the fastest selected pressure damping for the piston thermostat. '
            'Native constant-target extended work converges with both MTK choices. '
            'The reference box is stored in checkpoint chain state; ramps report no conserved extended energy.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

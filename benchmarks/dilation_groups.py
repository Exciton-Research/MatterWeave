"""LAMMPS dilate-group comparisons in every native pressure mode."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import AxisNPT,AnisotropicNPT,Cell,IsotropicNPT,LennardJones,StressNPT,TriclinicNPT
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.axis_pressure import system
from benchmarks.native_physics import reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    s,term = system(),LennardJones(cutoff=2.5)
    results = []
    for cls in (IsotropicNPT,AnisotropicNPT,AxisNPT,TriclinicNPT,StressNPT):
        for selected in ((),(0,2,4),tuple(range(len(s.ids)))):
            for ramp in (False,True):
                control = cls(.5,.001,.2,1.,mtk=False,dilate_particles=selected,tchain=3,pchain=3)
                if cls is AxisNPT:
                    control = replace(control,axes=('x','y'),couple='xy')
                if cls is StressNPT:
                    control = replace(control,deviatoric=(.00002,-.00001,-.00001,.00001,-.00002,.00001))
                if ramp:
                    control = replace(control,final_temperature=.7,final_pressure=.002,ramp_steps=12)
                tf,pf = (.7,.002) if ramp else (.5,.001)
                if cls is AxisNPT:
                    target = f'x .001 {pf} 1 y .001 {pf} 1 couple xy'
                elif cls is StressNPT:
                    target = ' '.join(f'{axis} {(.001 if i < 3 else 0)+dev:.17g} '
                        f'{(pf if i < 3 else 0)+dev:.17g} 1'
                        for i,(axis,dev) in enumerate(zip(('x','y','z','xy','xz','yz'),control.deviatoric)))
                else:
                    target = f'{"iso" if cls is IsotropicNPT else "aniso" if cls is AnisotropicNPT else "tri"} .001 {pf} 1'
                commands = ['pair_style lj/cut 2.5','pair_coeff * * 1 1','pair_modify shift yes']
                if issubclass(cls,TriclinicNPT):
                    commands.insert(0,'change_box all triclinic')
                group = 'group chosen id '+' '.join(str(i+1) for i in selected) if selected else 'group chosen empty'
                fixes = ['unfix integrate',group,
                    f'fix integrate all npt temp .5 {tf} .2 {target} tchain 3 pchain 3 '
                    'mtk no fixedpoint 0 0 0 flip no dilate chosen',
                    'fix_modify integrate temp full press tensor']
                with TemporaryDirectory() as tmp:
                    rows,atoms,cells = reference(Path(tmp),args.lmp,s,{},commands,.0002,12,
                        fixes=fixes,record_cells=True,independent_thermo=True)
                frames = list(periodic_md(s.positions,s.velocities,s.cell,model=term,npt=control,
                                         dt=.0002,steps=12,pressure=True))
                maximum = np.zeros(6)
                for f,row,a,cell in zip(frames,rows,atoms,cells):
                    current = f.settings.cell or Cell(f.settings.box)
                    maximum = np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
                        np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),
                        np.max(abs(np.array(f.pressure_tensor)-row[5:11])),
                        np.max(abs(np.array(current.vectors)-cell.vectors))])
                    if len(selected) != len(s.ids) and f.extended_energy is not None:
                        raise AssertionError('partial dilation must not claim conserved extended energy')
                if max(maximum) > 2e-9:
                    raise AssertionError((cls.__name__,selected,ramp,maximum))
                name = f'{cls.__name__}-{len(selected)}-ramp-{ramp}'
                path = args.out/(name+'.npz')
                save_checkpoint(path,frames[5])
                actual = list(restart(path,steps=7,pressure=True))
                if len(actual) != 8:
                    raise AssertionError('continuation count')
                for a,b in zip(actual,frames[5:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    if a.pressure_tensor != b.pressure_tensor or a.settings.cell != b.settings.cell:
                        raise AssertionError('inexact continuation')
                row = dict(case=name,dilate_particles=selected,frames=len(frames),exact_restart=True,
                    **dict(zip(('max_position','max_velocity','max_force','max_energy','max_pressure','max_cell'),map(float,maximum))))
                results.append(row)
                print(json.dumps(row),flush=True)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=results,reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026',
        conventions='LAMMPS fix npt dilate chosen, all-particle integration and global pressure/temperature. '
        'MTK disabled; origin fixedpoint; no flips. Empty/subset/full selections with constant/ramped targets '
        'and three-element chains in all five native pressure modes. '
        'Triclinic native symmetric shear splitting intentionally differs at finite timestep.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

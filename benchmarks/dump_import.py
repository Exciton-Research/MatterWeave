"""Import unchanged source custom dumps in all four coordinate conventions."""

import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,State,read_lammps_dump
from benchmarks.native_physics import write_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for name,periodic,tilts in (
        ('orthogonal',(True,True,True),(0.,)*3),('tilted',(True,True,True),(.6,-.4,.3)),
        ('partial',(True,False,True),(.6,-.4,.3)),('open',(False,False,False),(0.,)*3)):
        directory = args.out/name
        directory.mkdir(exist_ok=True)
        cell = Cell((4.,5.,6.),tilts,periodic)
        fractional = (2.1 if periodic[0] else .1,-1.8 if periodic[1] else .2,1.3 if periodic[2] else .3)
        state = State((1,2),(1.,2.),(cell.cartesian(fractional),cell.cartesian((.4,.4,.4))),
            ((.01,.02,.03),(-.02,.01,.01)),cell,step=17,types=(1,2),charges=(.1,-.1))
        write_data(directory/'system.data',state,{})
        coordinate_sets = dict(cartesian='x y z',scaled='xs ys zs',unwrapped='xu yu zu',scaled_unwrapped='xsu ysu zsu')
        lines = ['units lj','atom_style full','boundary '+' '.join('p' if p else 'f' for p in periodic),
            'read_data system.data','pair_style zero 1.0','pair_coeff * *',
            'change_box all x delta 2 2 y delta -3 -3 z delta .5 .5 remap units box',
            'reset_timestep 17','run 0']
        for label,coordinates in coordinate_sets.items():
            lines += [f'write_dump all custom {label}.dump id type mass {coordinates} ix iy iz vx vy vz q '
                      'modify sort id format float %.17g']
        (directory/'in.run').write_text('\n'.join(lines)+'\n')
        completed = subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=directory,capture_output=True,text=True,timeout=30)
        if completed.returncode:
            raise RuntimeError(completed.stdout[-4000:]+completed.stderr)
        for label in coordinate_sets:
            imported = read_lammps_dump(directory/(label+'.dump'))
            actual = imported.state
            differences = [np.max(abs(np.array(actual.positions)-state.positions)),
                           np.max(abs(np.array(actual.velocities)-state.velocities)),
                           np.max(abs(np.array(actual.cell.vectors)-state.cell.vectors))]
            # Source pack_xsu adds the encoded image offset before subtracting
            # IMGMAX=512, so its printed fractional values lose a few bits.
            position_bound = (4*np.finfo(float).eps*512*max(np.abs(cell.vectors).sum(axis=0))
                              if label == 'scaled_unwrapped' else 5e-14)
            if differences[0] > position_bound or max(differences[1:]) > 5e-14 or actual.step != 17 or actual.ids != state.ids:
                raise AssertionError((name,label,differences,actual))
            if (actual.charges != state.charges or actual.masses != state.masses or actual.types != state.types
                    or actual.cell.periodic != state.cell.periodic or imported.origin != (2.,-3.,.5)):
                raise AssertionError('imported identity, mass, charge, origin or boundaries')
            row = dict(case=name+'-'+label,max_position=float(differences[0]),max_velocity=float(differences[1]),
                       max_cell=float(differences[2]),step=actual.step,periodic=actual.cell.periodic,origin=imported.origin,
                       source_position_roundoff_bound=position_bound)
            results.append(row)
            print(json.dumps(row),flush=True)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=results,reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026',
        conventions='Unchanged source write_dump custom, four coordinate representations, nonzero origin, '
          'orthogonal/tilted/partial/open cells, atoms crossing periodic boundaries. '
          'Analytic source input coordinates, velocities, charges, masses and cells provide the independent expected state. '
          'Source pack_xsu loses low fractional bits through addition/subtraction of IMGMAX=512; '
          'the explicit coordinate-roundoff bound is recorded. '
          'Native tests additionally check finite-particle round trips, streamed frames and exact input-independent continuation.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

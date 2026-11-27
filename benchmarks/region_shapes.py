"""Cone/prism/ellipsoid wall validation, with explicit source corrections."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import ConeRegion,PrismRegion,EllipsoidRegion,Cell
from benchmarks.region_walls import compare


def shapes():
    records = []
    for axis in 'xyz':
        i = 'xyz'.index(axis)
        a,b = (j for j in range(3) if j != i)
        for side in ('in','out'):
            point = [5.,5.,5.]
            point[a],point[b] = (6.5,5.2) if side == 'in' else (8.,5.2)
            shape = ConeRegion(axis=axis,center=(5.,5.,5.),radii=(3.,1.5),lower=2.,upper=8.,side=side)
            records.append((f'cone-{axis}-{side}',shape,tuple(point),side == 'in'))
        point = [5.,5.,5.]
        point[i],point[a] = 2.6,6.7
        records.append((f'cone-{axis}-cap',replace(shape,side='in'),tuple(point),False))
    records.append(('cone-apex-out',ConeRegion(center=(5.,5.,5.),radii=(3.,0.),lower=2.,upper=8.,side='out'),(5.,5.,8.6),False))
    prism = PrismRegion((3.,7.,3.,7.,3.,7.),(.8,.5,-.4))
    for name,frac,side in (('in',(.2,.5,.2),'in'),('out-edge',(1.1,1.1,.6),'out'),('out-corner',(1.1,1.1,1.1),'out')):
        point = tuple(a+3. for a in Cell((4.,)*3,prism.tilts).cartesian(frac))
        records.append(('prism-'+name,replace(prism,side=side),point,side == 'in'))
    for permutation in range(3):
        axes = (3.,2.5,2.)
        for side,frac in (('in',(.6,.36,.35)),('out',(.95,.48,.4))):
            p = tuple(a*b for a,b in zip(axes,frac))
            rolled = axes[permutation:]+axes[:permutation]
            point = tuple(a+5. for a in (p[permutation:]+p[:permutation]))
            records.append((f'ellipsoid-{permutation}-{side}',EllipsoidRegion((5.,5.,5.),rolled,side),point,side == 'in'))
    records.append(('ellipsoid-sphere-limit',EllipsoidRegion((5.,5.,5.),(3.,)*3),(7.2,5.3,5.2),False))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for method in ('lj93','lj126','lj1043','harmonic','morse','colloid'):
        for name,region,point,dynamics in shapes():
            results.append(compare(name+'-'+method,region,point,method,args.lmp,args.out,diagnostic=name == 'cone-apex-out'))
            if dynamics and method != 'colloid':
                for bath in ('nve','nvt','npt'):
                    results.append(compare(name+'-'+method+'-'+bath,region,point,method,args.lmp,args.out,6,bath))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=results,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial',
        conventions='All cone axes and inside/outside frusta, cap and apex contacts; tilted prism interior faces and exterior edges/corners; ellipsoid semiaxis permutations and sphere limit. Source region/colloid differences use the same closed-form static corrections as the primitive-region benchmark. Source interior y-cone caps wrongly direct force along z: those caps are static comparisons with raw errors retained, plus a correction moving cap force/traction to y. Midpoint cone trajectories have no active cap, so no trajectory agreement is inferred across that source defect. Independent native derivatives use the actual energy. Wall traction is measured; partial xy MTK is off and completed thermo uses independent computes.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

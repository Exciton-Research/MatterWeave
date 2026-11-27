"""Molecular bare exclusions with complete periodic electrostatic images."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (Cell,State,SpecialBonds,PeriodicImages,Ewald,PPPM,
    DipoleEwald,DipoleCut,Coulomb,evaluate)
from benchmarks.longrange_images import point_case,polar_case


def system(skew=True,polar=False):
    return State(range(4),(1.,2.,1.,2.),
        ((.2,.3,.4),(.35,.32,.44),(.48,.45,.5),(.6,.52,.65)),
        ((.01,.02,.03),(-.01,-.02,-.03),(.02,.01,-.01),(-.02,-.01,.01)),
        Cell((1.2,1.4,1.7),(.15,.1,.1) if skew else (0.,)*3),
        charges=(.4,-.2,-.3,.1),types=(1,)*4 if polar else (1,2,1,2),
        semiaxes=((.1,)*3,)*4 if polar else None)


def analytic():
    records = []
    s = State((7,19),(1.,2.),((.2,.3,.4),(.4,.4,.5)),((0.,)*3,)*2,
        Cell((1.2,1.4,1.7),(.15,.1,.1)),charges=(.2,-.2),semiaxes=((.1,)*3,)*2)
    for polar in (False,True):
        moments = ((1,.02,-.03,.04),)
        bare = evaluate(s,[DipoleCut(.5,moments) if polar else Coulomb(cutoff=.5)],virial=True)
        for cutoff in (.15,3.53):
            inner = (DipoleEwald(cutoff,moments,alpha=1.3,kmax=5) if polar else
                     Ewald(cutoff=cutoff,alpha=1.3,kmax=5))
            full = evaluate(s,[PeriodicImages(inner)],virial=True)
            for weight in (0.,.25,1.):
                special = SpecialBonds(((7,19),),(0.,)*3,(weight,0.,.5))
                p = PeriodicImages(replace(inner,special_bonds=special))
                selected = evaluate(s,[p],virial=True)
                errors = dict(energy_error=abs(selected.energy-full.energy-(weight-1.)*bare.energy))
                for name in ('forces','virial','virial_lower')+(('torques',) if polar else ()):
                    if getattr(selected,name) is None:
                        continue
                    errors[name+'_error'] = float(np.max(abs(np.asarray(getattr(selected,name))-
                        np.asarray(getattr(full,name))-(weight-1.)*np.asarray(getattr(bare,name)))))
                # Each particle can be wrapped independently; the nearest bare
                # correction is invariant under those lattice translations.
                translation = s.cell.cartesian((2.,-1.,3.))
                moved = replace(s,positions=(s.positions[0],tuple(x+d for x,d in zip(s.positions[1],translation))))
                translated = evaluate(moved,[p],virial=True)
                errors['lattice_translation_error'] = max(abs(selected.energy-translated.energy),
                    float(np.max(abs(np.asarray(selected.forces)-translated.forces))))
                if max(errors.values()) > 2e-13:
                    raise AssertionError(errors)
                records.append(dict(solver=type(inner).__name__,cutoff=cutoff,weight=weight,**errors))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    for label,weights in (('zero',(0.,0.,.5)),('fractional',(.25,.5,.75)),('full',(1.,)*3)):
        special = SpecialBonds(((0,1),(1,2),(2,3)),(1.,)*3,weights)
        solvers = [('ewald',Ewald(cutoff=3.53,alpha=1.3,kmax=7,special_bonds=special)),
            ('mesh16',PPPM(cutoff=3.53,alpha=1.3,mesh=(16,)*3,order=8,special_bonds=special)),
            ('mesh32ik',PPPM(cutoff=3.53,alpha=1.3,mesh=(32,)*3,order=8,
                           differentiation='ik',special_bonds=special))]
        for solver,inner in solvers:
            for skew in (False,True):
                name = 'molecular-'+solver+'-'+label+('-tilt' if skew else '-orthogonal')
                for bath in ('nve','nvt'):
                    records.append(point_case(args,name,system(skew),inner,bath))
            records.append(point_case(args,'molecular-'+solver+'-'+label+'-piston',system(False),inner,'npt'))
        inner = DipoleEwald(3.53,((1,.02,-.03,.04),),alpha=1.3,kmax=5,special_bonds=special)
        for skew in (False,True):
            for bath in ('nve','nvt'):
                records.append(polar_case(args,'molecular-dipole-'+label+('-tilt' if skew else '-orthogonal'),
                                          system(skew,True),inner,bath))
        records.append(polar_case(args,'molecular-dipole-'+label+'-piston',system(False,True),inner,'npt'))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,analytic=analytic(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial KSPACE/DIPOLE/MOLECULE',
        conventions='Compact molecular chains have unique nearest pairs inside the real cutoff. Source harmonic bonds have zero stiffness and define topology only. Native subtracts one missing bare interaction and retains every periodic replica. Raw source trajectories remain recorded. Same-state controls correct the source erfc approximation and rounded coul/long Gaussian coefficient. For zero-weight pairs, source dipole/long keeps screened-minus-bare forces/torques but omits that energy; the correction restores it without changing reference code. PPPM is compared with source direct Ewald. NPT disables MTK and uses translational pressure. Native winding/image-resolved molecular topology remains unsupported.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

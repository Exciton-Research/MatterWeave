"""Unchanged MOD/MOD-C controls and conservative energy refinement."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import AxisNPT,Cell,State,TersoffModified,TersoffModifiedMixture,evaluate
from matterweave.array_md import periodic_md
from benchmarks.tersoff_zbl import compare,MVV2E
from tests.test_tersoff_modified import independent_energy,model,system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,provenance = [],{}
    for filename,constant,heterogeneous in (('Si.tersoff.mod',False,False),
            ('Si.tersoff.modc',True,False),('GaN.streitz+tersoff.mod',False,True)):
        args.potential = (args.potentials/filename).resolve()
        provenance[filename] = dict(sha256=hashlib.sha256(args.potential.read_bytes()).hexdigest())
        mapping = ('Ga','N','Ga') if heterogeneous else ('Si','Si','Si')
        p = TersoffModifiedMixture.from_file(args.potential,type_elements=tuple(enumerate(mapping,1)),constant_term=constant)
        source_style = 'tersoff/mod/c' if constant else 'tersoff/mod'
        types = (1,2,3,2)
        masses = tuple((14.007 if t == 2 else 69.723)*MVV2E for t in types) if heterogeneous else (28.0855*MVV2E,)*4
        s = State(range(4),masses,((2.,2.,2.),(3.3,2.2,2.1),(2.4,3.4,2.3),(3.5,3.5,2.7)),
            ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.),(-.01,.03,.01)),Cell((8.,)*3),types=types)
        for bath in ('static','nve','nvt','npt'):
            records.append(compare(args,filename+'-cluster',s,p,mapping,bath,source_style=source_style))
        if not heterogeneous:
            single = TersoffModified.from_file(args.potential,element='Si',constant_term=constant)
            for r in (2.7,3.,3.29,3.4):
                dimer = State((0,1),(28.0855*MVV2E,)*2,((2.,2.,2.),(2.+r,2.,2.)),
                    ((.01,.02,.03),(-.02,.01,.01)),Cell((8.,)*3))
                records.append(compare(args,filename+'-dimer-'+str(r),dimer,single,('Si',),'static',source_style=source_style))
    analytic = []
    for c0 in (0.,.4):
        s,p = system(),replace(model(),c0=c0)
        expected,actual = independent_energy(s,p),evaluate(s,[p]).energy
        if abs(actual-expected) > 3e-15:
            raise AssertionError(('independent energy',c0,actual,expected))
        analytic.append(dict(c0=c0,expected=expected,actual=actual,error=abs(actual-expected)))
    refinements = []
    for mode,extra in (('nve',{}),('npt',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),mtk=False)))):
        drift = []
        s = replace(system(),cell=Cell((8.,)*3))
        for dt in (.004,.002,.001):
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[model()],dt=dt,steps=round(.08/dt),pressure=True,**extra))
            energies = [f.extended_energy if extra else f.potential_energy+f.kinetic_energy for f in frames]
            drift.append(max(abs(e-energies[0]) for e in energies))
        if min(drift[i]/drift[i+1] for i in range(2)) < 3.7:
            raise AssertionError(('energy refinement',mode,drift))
        refinements.append(dict(mode=mode,timesteps=[.004,.002,.001],duration=.08,energy_drift=drift))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,potential_files=provenance,independent_energies=analytic,energy_refinement=refinements,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, MANYBODY, serial',
        conventions='Identical published MOD/MOD-C triplet coefficients; explicit metal-unit conversions '
          'as in the Tersoff/ZBL runner. GaN controls validate the short-range component in isolation, '
          'without claiming that it is the complete fitted ionic-covalent force field. '
          'Native analytic bond order is evaluated without source asymptotic truncation; exponential '
          'environment weights are not clipped. All test configurations stay inside the common finite range. '
          'Optional source bond-length shift and NULL mappings require separate support.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

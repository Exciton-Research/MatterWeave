"""Source radial shifts for every native Tersoff variant and ignored types."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,ShiftedTersoff,State,TersoffMixture,TersoffZBLMixture,TersoffModifiedMixture
from benchmarks.tersoff_zbl import compare,MVV2E


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,provenance = [],{}
    cases = ((TersoffMixture,'SiC.tersoff','tersoff',('Si','C','Si',None),False),
        (TersoffZBLMixture,'SiC.tersoff.zbl','tersoff/zbl',('Si','C','Si',None),False),
        (TersoffModifiedMixture,'Si.tersoff.mod','tersoff/mod',('Si','Si','Si',None),False),
        (TersoffModifiedMixture,'Si.tersoff.modc','tersoff/mod/c',('Si','Si','Si',None),True),
        (TersoffModifiedMixture,'GaN.streitz+tersoff.mod','tersoff/mod',('Ga','N','Ga',None),False))
    mass = {'Si':28.0855,'C':12.011,'Ga':69.723,'N':14.007,None:40.}
    for cls,filename,style,mapping,constant in cases:
        args.potential = (args.potentials/filename).resolve()
        provenance[filename] = hashlib.sha256(args.potential.read_bytes()).hexdigest()
        options = dict(constant_term=constant) if cls is TersoffModifiedMixture else {}
        base = cls.from_file(args.potential,type_elements=tuple(enumerate(mapping,1)),**options)
        for shift in (-.1,.1):
            p = ShiftedTersoff(base,shift)
            s = State(range(4),tuple(mass[e]*MVV2E for e in mapping),
                ((2.,2.,2.),(3.3,2.2,2.1),(2.4,3.4,2.3),(3.3,2.2,2.1)),
                ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.),(-.01,.03,.01)),Cell((10.,)*3),types=(1,2,3,4))
            source_style = style+f' shift {shift:.17g}'
            name = filename+'-shift-'+str(shift)
            for bath in ('static','nve','nvt','npt'):
                records.append(compare(args,name,s,p,mapping,bath,source_style=source_style))
            # The first active pair lies beyond the original unlike cutoff
            # for negative shift, and beyond the reduced cutoff for positive.
            cutoff = base._parameters(1,2,2).cutoff
            r = cutoff+(.05 if shift < 0 else -.05)
            s = State(range(4),s.masses,((2.,2.,2.),(2.+r,2.,2.),(8.,8.,8.),(2.+r,2.,2.)),
                s.velocities,s.cell,types=s.types)
            records.append(compare(args,name+'-outer-support',s,p,mapping,'static',source_style=source_style))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,potential_files=provenance,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, MANYBODY, serial',
        conventions='Radial distances use r+shift, angles and force directions retain actual geometry. '
          'Both signs, active aliases and NULL centers are compared through source shift keywords. '
          'Source zero overlay completes NULL coefficients; shifts fit inside its neighbor skin. '
          'Native search radius always covers the full shifted analytic support, independent of a skin. '
          'Explicit metal-unit conversions, full 3N temperature and selected-axis MTK-off pressure '
          'follow the Tersoff/ZBL runner. GaN comparisons check the short-range component only.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

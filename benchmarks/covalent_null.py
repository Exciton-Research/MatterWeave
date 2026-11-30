"""Direct source controls for excluded covalent atom types and aliases."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,State,StillingerWeberMixture,TersoffMixture,TersoffZBLMixture,TersoffModifiedMixture
from benchmarks.tersoff_zbl import compare,MVV2E


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,provenance = [],{}
    cases = ((StillingerWeberMixture,'Si.sw','sw',('Si','Si','Si',None),False),
        (TersoffMixture,'SiC.tersoff','tersoff',('Si','C','Si',None),False),
        (TersoffZBLMixture,'SiC.tersoff.zbl','tersoff/zbl',('Si','C','Si',None),False),
        (TersoffModifiedMixture,'Si.tersoff.mod','tersoff/mod',('Si','Si','Si',None),False),
        (TersoffModifiedMixture,'Si.tersoff.modc','tersoff/mod/c',('Si','Si','Si',None),True))
    for cls,filename,style,mapping,constant in cases:
        args.potential = (args.potentials/filename).resolve()
        provenance[filename] = hashlib.sha256(args.potential.read_bytes()).hexdigest()
        options = dict(constant_term=constant) if cls is TersoffModifiedMixture else {}
        p = cls.from_file(args.potential,type_elements=tuple(enumerate(mapping,1)),**options)
        masses = tuple((40. if e is None else 12.011 if e == 'C' else 28.0855)*MVV2E for e in mapping)
        s = State(range(4),masses,((2.,2.,2.),(3.3,2.2,2.1),(2.4,3.4,2.3),(3.3,2.2,2.1)),
            ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.),(-.01,.03,.01)),Cell((10.,)*3),types=(1,2,3,4))
        for bath in ('static','nve','nvt','npt'):
            records.append(compare(args,filename+'-NULL',s,p,mapping,bath,source_style=style))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,potential_files=provenance,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, MANYBODY, serial',
        conventions='Excluded type overlaps an active atom initially and contributes neither central '
          'nor neighbor covalent energy/forces/work. It still participates in global kinetic energy '
          'and thermostat/barostat dynamics. Native type_elements None maps to source NULL; a zero '
          'overlay completes source pair coefficients. Same explicit metal-unit conversions, full '
          '3N temperature and selected-axis MTK-off pressure as the Tersoff/ZBL runner.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

"""Direct HDNNP controls for compact radial and angular neural descriptors."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,State
from benchmarks.n2p2_import import compare
from tests.test_compact_neural_network import compact_fixture
from tests.test_n2p2 import state,MAPPING


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--n2p2',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,provenance = [],{}
    data = args.n2p2/'examples/potentials'
    for name,element in (('Anisole_SCAN','O'),('Ethylbenzene_SCAN',None),('DMABN_SCAN','N')):
        folder = (data/name).resolve()
        provenance[name] = {f.name:dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size)
                            for f in folder.iterdir() if f.name in ('input.nn','scaling.data') or f.name.startswith('weights.')}
        mapping = ((1,'H'),(2,'C'))+(((3,element),) if element is not None else ())
        # Small explicit configurations test the numerical model function.
        # They make no claim of physical accuracy outside the training domain.
        positions = ((17.,18.,19.),(18.7,18.2,19.1),(19.9,19.3,18.9),
                     (18.9,20.7,19.2),(17.3,20.4,19.4),(16.1,19.3,19.1))
        types = (1,2,2,3 if element else 2,2,1)
        masses = tuple(1. if t == 1 else 12. if t == 2 else 16. if element == 'O' else 14. for t in types)
        s = State(range(6),masses,positions,((.001,.002,.003),(-.002,.001,.001),(.002,-.001,0.),
            (0.,.001,-.001),(-.001,.003,.002),(.001,-.002,.002)),Cell((40.,)*3),types=types)
        for bath in ('static','nve','nvt','npt'):
            records.append(compare(args,'published-'+name,folder,s,mapping,bath=bath))
    synthetic = args.out/'synthetic-models'
    for subtype in ('p1','p2','p3','p4','p1a','p2a','p3a','p4a','e'):
        directory = (synthetic/subtype).resolve()
        compact_fixture(directory,subtype)
        for bath in (('static','nve','nvt','npt') if subtype == 'p2a' else ('static',)):
            records.append(compare(args,'synthetic-'+subtype,directory,state(),MAPPING,
                length=.8,energy=1.6,bath=bath,synthetic=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,published_model_files=provenance,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, ML-HDNNP, serial n2p2 v2.2.0',
        n2p2_archive_sha256='4acaa255632a7b9811d7530fd52ac7dd0bb3a8e3a3cf8512beadd29b62c1bfef',
        conventions='Direct source HDNNP comparison using identical model settings/scaling/weights. '
          'Compact types 20/21/22 use their own radial and angular support, independent of cutoff_type. '
          'Asymmetric subtypes modify the radial core only. Exact collinear angular triplets are omitted '
          'as in n2p2 v2.2.0. Published model comparisons validate numerical evaluation, not accuracy of '
          'test configurations outside the training domain. Source types are canonical element labels, '
          'NULL uses a zero overlay, all temperatures use full 3N and selected pressure disables MTK.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

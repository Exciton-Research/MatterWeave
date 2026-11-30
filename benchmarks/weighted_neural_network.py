"""HDNNP comparisons for every atomic-number-weighted descriptor family."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np

from benchmarks.n2p2_import import compare
from tests.test_n2p2 import state,MAPPING
from tests.test_weighted_neural_network import weighted_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    variants = [(f'cutoff-{i}',dict(cutoff=i)) for i in range(9)]
    variants += [('compact-'+s,dict(subtype=s)) for s in ('p1','p2','p3','p4','p1a','p2a','p3a','p4a','e')]
    for name,options in variants:
        directory = (args.out/'synthetic-models'/name).resolve()
        weighted_fixture(directory,**options)
        for bath in (('static','nve','nvt','npt') if name == 'compact-p2a' else ('static',)):
            records.append(compare(args,'weighted-'+name,directory,state(),MAPPING,
                length=.8,energy=1.6,bath=bath,synthetic=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, ML-HDNNP, serial n2p2 v2.2.0',
        n2p2_archive_sha256='4acaa255632a7b9811d7530fd52ac7dd0bb3a8e3a3cf8512beadd29b62c1bfef',
        conventions='Direct unchanged HDNNP using the same generated settings/statistics/weights. '
          'Source weighted descriptors 12/13/23/24/25 are converted to exact native resolved-species '
          'linear combinations using atomic numbers, folded into the first network layer. '
          'Aliases, NULL, nontrivial scaling, normalized data and explicit units are present in every control. '
          'Canonical source species preserve physical particles; NULL uses a zero overlay. '
          'Selected-axis pressure disables MTK; full 3N temperature and fixed origin.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

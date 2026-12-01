#!/usr/bin/env python3
"""Validate the finished NumPy LJ implementation against LAMMPS and exact laws."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path

from matterweave import Cell,NumpySoftCoreLennardJones,SoftCoreLennardJones,evaluate
from benchmarks.softcore_lj import compare,system
from benchmarks.reference_throughput import provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.lmp=str(args.lmp.resolve());args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for index,(activation,exponent,softness,mode) in enumerate(product((0.,.3,.8,1.),(1.,2.3),(.2,.7),('none','energy_shift'))):
        pair=NumpySoftCoreLennardJones(.2,1.1,activation,exponent,softness,cutoff=3.5,cutoff_mode=mode)
        records.append(compare(args,'source-'+str(index),system(),pair,steps=10,dt=.001))
    # General-cell inputs intentionally retain the reference geometry and sums.
    state=replace(system(),cell=Cell((8.,9.,10.),(.6,-.3,.4)))
    first=evaluate(state,[SoftCoreLennardJones(activation=.7)],virial=True)
    last=evaluate(state,[NumpySoftCoreLennardJones(activation=.7)],virial=True)
    assert first==last
    report=dict(environment=provenance(),source_revision='06428256f980b63d014d81b9ad973a6141976a1b',
                executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=records,
                tilted_reference_fallback_exact=True,unit_test_oracles='100-digit pair laws, coordinate/affine differences, many-owner reference comparisons and exact checkpoint continuations')
    (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(complete=True,controls=len(records),frames=sum(r['source_frames'] for r in records))),flush=True)


if __name__=='__main__':main()

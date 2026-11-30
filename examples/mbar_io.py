#!/usr/bin/env python3
"""Read source MBAR vectors, or write and solve an exact finite-state example."""

import argparse
from dataclasses import asdict
import json
from math import log
from pathlib import Path

from matterweave import MBARSample,read_mbar,write_mbar,multistate_free_energy


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--window',type=int,default=100);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();path=args.input
    if path is None:
        path=args.out.with_suffix('.mbar');weights=((1,2,1),(2,1,3),(3,3,1));samples=[]
        if args.window<max(map(sum,weights)):parser.error('generated example requires a window of at least seven steps')
        for state,row in enumerate(weights):
            offset=0
            for x,count in enumerate(row):
                for _ in range(count):offset+=1;samples.append(MBARSample(state*args.window+offset,tuple(-log(target[x]) for target in weights)))
        write_mbar(path,samples)
    data=read_mbar(path,args.window);result=multistate_free_energy(data.reduced_potentials,data.sample_counts);args.out.write_text(json.dumps(dict(sample_counts=data.sample_counts,samples=len(data.samples),result=asdict(result)),indent=2)+'\n')


if __name__=='__main__':main()

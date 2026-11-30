#!/usr/bin/env python3
"""Derive concentric shell labels and analyze their translational temperatures."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,spherical_chunks,chunk_kinetics
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--center',nargs=3,type=float,default=(3.,3.,2.));parser.add_argument('--radii',nargs=2,type=float,default=(.25,3.));parser.add_argument('--bins',type=int,default=4);parser.add_argument('--compress',action='store_true');parser.add_argument('--periodic',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State(range(4),(1.,2.,3.,4.),((2.,2.,2.),(3.,2.5,2.),(2.5,3.5,2.25),(4.25,3.,2.75)),((.1,.2,.3),)*4,Cell((8.,)*3));shells=spherical_chunks(s,args.center,args.radii,args.bins,compress=args.compress,periodic=args.periodic);kinetics=chunk_kinetics(s,shells.assignments,chunks=shells.labels);text=json.dumps(dict(shells=asdict(shells),kinetics=asdict(kinetics)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

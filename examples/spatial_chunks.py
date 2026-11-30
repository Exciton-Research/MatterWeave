#!/usr/bin/env python3
"""Derive spatial chunk labels and analyze their translational temperatures."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,spatial_chunks,chunk_kinetics
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--axes',nargs='+',choices=('x','y','z'),default=('x','y'));parser.add_argument('--width',type=float,default=.5);parser.add_argument('--compress',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State(range(4),(1.,2.,3.,4.),((2.,2.,2.),(6.,2.,2.),(2.,6.,2.),(6.,6.,2.)),((.1,.2,.3),)*4,Cell((8.,)*3));bins=spatial_chunks(s,tuple((axis,'lower',args.width) for axis in args.axes),compress=args.compress);kinetics=chunk_kinetics(s,bins.assignments,chunks=bins.labels);text=json.dumps(dict(bins=asdict(bins),kinetics=asdict(kinetics)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Derive cylindrical chunk labels and observe their translational temperatures."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,cylindrical_chunks,chunk_kinetics
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--axis',choices=('x','y','z'),default='z');parser.add_argument('--compress',action='store_true');parser.add_argument('--radial-images',choices=('none','cartesian'),default='none');parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State(range(4),(1.,2.,3.,4.),((2.,2.,2.),(3.,2.5,2.),(2.5,3.5,2.25),(4.25,3.,2.75)),((.1,.2,.3),)*4,Cell((8.,)*3));bins=cylindrical_chunks(s,(args.axis,'lower',.5),(.375,.375),(.03125,.375),4,compress=args.compress,radial_images=args.radial_images);kinetics=chunk_kinetics(s,bins.assignments,chunks=bins.labels);text=json.dumps(dict(bins=asdict(bins),kinetics=asdict(kinetics)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

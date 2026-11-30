#!/usr/bin/env python3
"""Measure mass-weighted spatial flow and per-bin thermal temperatures."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,profile_kinetics
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--bins',nargs=3,type=int,default=(2,1,1));parser.add_argument('--streaming-axes',nargs=3,type=int,choices=(0,1),default=(1,1,1));parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,2.,1.,2.),((1.,1.,1.),(2.,1.,1.),(5.,1.,1.),(6.,1.,1.)),((0.,1.,2.),(2.,3.,4.),(4.,1.,0.),(2.,1.,2.)),Cell((8.,)*3))
    text=json.dumps(asdict(profile_kinetics(state,args.bins,streaming_axes=args.streaming_axes)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

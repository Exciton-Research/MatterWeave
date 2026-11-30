#!/usr/bin/env python3
"""Measure a group's net force, torque and instantaneous force power."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,evaluate,force_moments
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--intrinsic',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.input:
        run=read_run(args.input);result=force_moments(run.state,evaluate(run.state,run.potentials),intrinsic=args.intrinsic)
    else:
        state=State((17,-7),(1.,1.),((-1.,0.,0.),(1.,0.,0.)),((0.,-.3,0.),(0.,.3,0.)));result=force_moments(state,((0.,-2.,0.),(0.,2.,0.)))
    text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

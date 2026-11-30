#!/usr/bin/env python3
"""Measure collective angular velocity, retained modes and rotational energy."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,group_rotation
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--ids',help='comma-separated particle IDs');parser.add_argument('--intrinsic',action='store_true');parser.add_argument('--tolerance',type=float,default=1e-12);parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:state=State((17,23),(1.,1.),((-1.,0.,0.),(1.,0.,0.)),((0.,-.2,0.),(0.,.2,0.)),radii=(.5,.5),angular_velocities=((0.,0.,.2),)*2)
    ids=None if args.ids is None else tuple(int(value) for value in args.ids.split(',') if value);result=group_rotation(state,ids=ids,intrinsic=args.intrinsic,eigen_tolerance=args.tolerance);text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

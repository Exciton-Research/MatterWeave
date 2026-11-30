#!/usr/bin/env python3
"""Measure group inertia and angular momentum, including finite spin."""

import argparse
import json
from pathlib import Path

from matterweave import State,inertia_tensor,angular_momentum
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:state=State((17,23),(1.,1.),((-1.,0.,0.),(1.,0.,0.)),((0.,-.2,0.),(0.,.2,0.)),radii=(.5,.5),angular_velocities=((0.,0.,.2),)*2)
    result=dict(inertia=inertia_tensor(state),angular_momentum=angular_momentum(state),point_inertia=inertia_tensor(state,intrinsic=False),orbital_momentum=angular_momentum(state,intrinsic=False));text=json.dumps(result,indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

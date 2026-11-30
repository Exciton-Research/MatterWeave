#!/usr/bin/env python3
"""Remove a snapshot's selected linear and orbital angular momentum."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,momentum_correction
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--linear',nargs=3,type=int,choices=(0,1),default=(1,1,1));parser.add_argument('--angular',action='store_true');parser.add_argument('--rescale',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State((0,1),(1.,1.),((-1.,0.,0.),(1.,0.,0.)),((.5,-.25,.125),(.5,.25,-.125)))
    text=json.dumps(asdict(momentum_correction(state,linear=args.linear,angular=args.angular,rescale=args.rescale)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

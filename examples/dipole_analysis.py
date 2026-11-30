#!/usr/bin/env python3
"""Measure an origin-independent dipole from a native JSON state or charge pair."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,dipole_moment
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--center',choices=('mass','geometry'),default='mass');parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State((0,1),(1.,3.),((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,charges=(1.,2.))
    text=json.dumps(asdict(dipole_moment(state,center=args.center)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Observe temperature after removing collective drift and rotation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,rotation_kinetics
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,)*4,((1.,0.,0.),(-1.,0.,0.),(0.,1.,0.),(0.,-1.,0.)),((.02,.3,0.),(-.02,-.3,0.),(-.3,.02,0.),(.3,-.02,0.)));text=json.dumps(asdict(rotation_kinetics(state)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

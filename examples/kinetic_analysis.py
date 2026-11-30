#!/usr/bin/env python3
"""Measure selected velocity components and optionally remove group drift."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,kinetic_analysis
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--remove-com',action='store_true');parser.add_argument('--axes',nargs=3,type=int,choices=(0,1),default=(1,1,1));parser.add_argument('--extra-dof',type=float);parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State((7,9),(1.,3.),((0.,)*3,)*2,((1.,2.,3.),(-1.,0.,1.)))
    text=json.dumps(asdict(kinetic_analysis(state,axes=args.axes,remove_com=args.remove_com,extra_dof=args.extra_dof)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

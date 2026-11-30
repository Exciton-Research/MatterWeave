#!/usr/bin/env python3
"""Create seeded mass-scaled velocities and normalize their thermal energy."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,velocity_initialization
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--temperature',type=float,default=.2);parser.add_argument('--seed',type=int,default=71219);parser.add_argument('--distribution',choices=('uniform','gaussian'),default='uniform');parser.add_argument('--loop',choices=('all','local','geom'),default='all');parser.add_argument('--angular',action='store_true');parser.add_argument('--add',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,2.,3.,4.),((0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)),((0.,)*3,)*4)
    text=json.dumps(asdict(velocity_initialization(state,args.temperature,args.seed,distribution=args.distribution,loop=args.loop,remove_angular=args.angular,add=args.add)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

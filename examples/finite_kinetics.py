#!/usr/bin/env python3
"""Observe intrinsic and translational kinetic moments of finite particles."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,finite_kinetics
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--mode',choices=('all','rotate'),default='all');parser.add_argument('--remove-com',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,)*4,tuple((float(i),0.,0.) for i in range(4)),((.1,.2,.3),)*4,radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);result=finite_kinetics(state,mode=args.mode,remove_com=args.remove_com);text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

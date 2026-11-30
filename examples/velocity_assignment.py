#!/usr/bin/env python3
"""Assign selected velocity components or a clamped spatial ramp."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,set_velocities,ramp_velocities
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--style',choices=('set','ramp'),default='set');parser.add_argument('--add',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,)*4,tuple((0.,float(i),0.) for i in range(4)),((.1,.2,.3),)*4)
    result=set_velocities(state,(.25,None,-.1),add=args.add) if args.style=='set' else ramp_velocities(state,'x',(-.1,.2),'y',(0.,3.),add=args.add);text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Reduce particle velocity fields from a JSON state or a small example."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,particle_reduce
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--mode',choices=('sum','min','minabs','max','maxabs','ave','sumsq','avesq','sumabs','aveabs'),default='ave');parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State(range(4),(1.,)*4,((0.,)*3,)*4,((.1,-.3,.4),(-.2,.4,.2),(.3,-.5,.1),(-.4,.6,.3)));result=particle_reduce(s,s.velocities,mode=args.mode);text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

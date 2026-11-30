#!/usr/bin/env python3
"""Measure charged chunks from a JSON state or a four-owner example."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,chunk_dipoles
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--center',choices=('mass','geometry'),default='mass');parser.add_argument('--out',type=Path);args=parser.parse_args();state=read_run(args.input).state if args.input else State(range(4),(1.,3.,2.,4.),((0.,0.,0.),(1.,0.,0.),(0.,2.,0.),(0.,3.,0.)),((0.,)*3,)*4,charges=(1.,2.,-.5,.25));rank={pid:i for i,pid in enumerate(sorted(state.ids))};labels=tuple(1+rank[pid]//2 for pid in state.ids);result=chunk_dipoles(state,labels,center=args.center);text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Reduce velocity rows by chunk and spread the selected statistics to owners."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,chunk_reduce,spread_chunk_values
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--mode',choices=('sum','min','max','mean'),default='mean');parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,)*4,((0.,)*3,)*4,((.1,.2,.3),(.2,.1,.3),(-.1,-.2,0.),(-.2,-.1,0.)));rank={pid:i for i,pid in enumerate(sorted(state.ids))};labels=tuple(1+rank[pid]//2 for pid in state.ids);result=chunk_reduce(state,labels,state.velocities,mode=args.mode);text=json.dumps(dict(reduction=asdict(result),spread=spread_chunk_values(state,labels,result)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Observe chunk mass centers, shapes, angular momentum and collective rotation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,chunk_mechanics
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--wrap-center',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,)*4,((9.,0.,0.),(7.,0.,0.),(8.,2.,0.),(8.,-2.,0.)),((0.,.3,0.),(0.,-.3,0.),(-.6,0.,0.),(.6,0.,0.)),Cell((8.,)*3));labels=tuple(1+i//2 for i in range(len(state.ids)));text=json.dumps(asdict(chunk_mechanics(state,labels,wrap_center=args.wrap_center)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

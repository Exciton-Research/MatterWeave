#!/usr/bin/env python3
"""Classify a JSON input or an FCC crystal by common-neighbor topology."""

import argparse
from itertools import product
import json
from pathlib import Path

from matterweave import State,Cell,common_neighbor_analysis
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--cutoff',type=float,default=1.6)
    parser.add_argument('--images',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:
        basis=((0.,0.,0.),(0.,.5,.5),(.5,0.,.5),(.5,.5,0.))
        positions=tuple(tuple(2*(a+b) for a,b in zip(shift,point)) for shift in product(range(3),repeat=3) for point in basis)
        state=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((6.,)*3))
    result=common_neighbor_analysis(state,args.cutoff,images=args.images)
    text=json.dumps(dict(ids=result.ids,patterns=result.patterns,labels=result.labels,
        neighbor_counts=result.neighbor_counts,signatures=result.signatures),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Analyze planar bond order in a triangular crystal or native JSON input."""

import argparse
from itertools import product
import json
from math import sqrt
from pathlib import Path

from matterweave import State,Cell,hexatic_order
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--cutoff',type=float,default=1.1)
    parser.add_argument('--degree',type=int,default=6)
    parser.add_argument('--neighbors',default='6',help='nonnegative count or all')
    parser.add_argument('--images',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:
        positions=tuple((a+x,(b+y)*sqrt(3.),0.) for a,b in product(range(3),repeat=2) for x,y in ((0.,0.),(.5,.5)))
        state=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((3.,3*sqrt(3.),1.),periodic=(True,True,False)))
    neighbors=None if args.neighbors=='all' else int(args.neighbors)
    result=hexatic_order(state,args.cutoff,degree=args.degree,neighbors=neighbors,images=args.images)
    text=json.dumps(dict(ids=result.ids,degree=result.degree,components=result.rows,
        magnitudes=result.magnitudes,neighbor_counts=result.neighbor_counts),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

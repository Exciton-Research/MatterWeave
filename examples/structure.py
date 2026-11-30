#!/usr/bin/env python3
"""Analyze a saved run input, or a perfect FCC crystal when no input is given."""

import argparse
from itertools import product
import json
from pathlib import Path

from matterweave import State,Cell,coordination_numbers,centrosymmetry,radial_distribution
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,help='native JSON run input to analyze without running dynamics')
    parser.add_argument('--cutoff',type=float,default=1.6)
    parser.add_argument('--bins',type=int,default=20)
    parser.add_argument('--neighbors',default='fcc',help='fcc, bcc or a positive even integer')
    parser.add_argument('--images',action='store_true')
    parser.add_argument('--dimension',type=int,choices=(2,3),default=3)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:
        basis=((0.,0.,0.),(0.,.5,.5),(.5,0.,.5),(.5,.5,0.))
        positions=tuple(tuple(2*(a+b) for a,b in zip(shift,point)) for shift in product(range(3),repeat=3) for point in basis)
        state=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((6.,)*3))
    neighbors=args.neighbors if args.neighbors in ('fcc','bcc') else int(args.neighbors)
    rdf=radial_distribution(state,args.cutoff,args.bins,dimension=args.dimension,images=args.images)
    result=dict(ids=tuple(state.ids),coordination=coordination_numbers(state,args.cutoff,images=args.images),
        centrosymmetry=centrosymmetry(state,args.cutoff,neighbors,images=args.images),rdf=rdf.rows,ordered_counts=rdf.counts)
    text=json.dumps(result,indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

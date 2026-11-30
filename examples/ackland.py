#!/usr/bin/env python3
"""Classify a perfect FCC crystal or coordinates from a native JSON input."""

import argparse
from itertools import product
import json
from pathlib import Path

from matterweave import State,Cell,ackland_analysis
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--cutoff',type=float,default=2.1);parser.add_argument('--legacy',action='store_true');parser.add_argument('--images',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:
        basis=((0.,0.,0.),(0.,.5,.5),(.5,0.,.5),(.5,.5,0.));positions=tuple(tuple(2.2*(a+b) for a,b in zip(shift,point)) for shift in product(range(3),repeat=3) for point in basis);state=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((6.6,)*3))
    r=ackland_analysis(state,args.cutoff,legacy=args.legacy,images=args.images);text=json.dumps(dict(ids=r.ids,patterns=r.patterns,labels=r.labels,neighbor_counts=r.neighbor_counts,inner_counts=r.inner_counts,outer_counts=r.outer_counts,reference_distances=r.reference_distances,histograms=r.histograms,legacy=r.legacy),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

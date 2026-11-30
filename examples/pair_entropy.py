#!/usr/bin/env python3
"""Compute pair entropy for a perfect FCC crystal or native JSON coordinates."""

import argparse
from itertools import product
import json
from pathlib import Path

from matterweave import State,Cell,pair_entropy
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--sigma',type=float,default=.17);parser.add_argument('--cutoff',type=float,default=2.1);parser.add_argument('--local',action='store_true');parser.add_argument('--density-cutoff',type=float);parser.add_argument('--average-cutoff',type=float);parser.add_argument('--images',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:
        basis=((0.,0.,0.),(0.,.5,.5),(.5,0.,.5),(.5,.5,0.));positions=tuple(tuple(2.2*(a+b) for a,b in zip(shift,point)) for shift in product(range(3),repeat=3) for point in basis);state=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((6.6,)*3))
    r=pair_entropy(state,args.sigma,args.cutoff,local=args.local,density_cutoff=args.density_cutoff,average_cutoff=args.average_cutoff,images=args.images);text=json.dumps(dict(ids=r.ids,values=r.values,raw_values=r.raw_values,neighbor_counts=r.neighbor_counts,density_counts=r.density_counts,scaled_densities=r.scaled_densities,radii=r.radii,sigma=r.sigma),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

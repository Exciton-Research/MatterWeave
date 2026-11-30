#!/usr/bin/env python3
"""Analyze bond order in a JSON input or a perfect FCC crystal."""

import argparse
from itertools import product
import json
from pathlib import Path

from matterweave import State,Cell,bond_orientational_order,orientational_coordination
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--cutoff',type=float,default=1.6)
    parser.add_argument('--neighbors',default='12',help='positive neighbor count or all')
    parser.add_argument('--degrees',type=int,nargs='+',default=(4,6,8,10,12))
    parser.add_argument('--components',type=int,default=6)
    parser.add_argument('--threshold',type=float,default=.5)
    parser.add_argument('--images',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:
        basis=((0.,0.,0.),(0.,.5,.5),(.5,0.,.5),(.5,.5,0.))
        positions=tuple(tuple(2*(a+b) for a,b in zip(shift,point)) for shift in product(range(3),repeat=3) for point in basis)
        state=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((6.,)*3))
    neighbors=None if args.neighbors=='all' else int(args.neighbors)
    order=bond_orientational_order(state,args.cutoff,degrees=args.degrees,neighbors=neighbors,
        wl=True,wl_hat=True,components=args.components,images=args.images)
    result=dict(ids=order.ids,degrees=order.degrees,ql=order.ql,wl=order.wl,wl_hat=order.wl_hat,
        standard_rows=order.rows,source_rows=order.source_rows,neighbor_counts=order.neighbor_counts,
        connections=orientational_coordination(state,args.cutoff,degree=args.components,
            neighbors=neighbors,threshold=args.threshold,images=args.images))
    text=json.dumps(result,indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

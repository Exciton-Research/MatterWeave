#!/usr/bin/env python3
"""Analyze spatial clusters, explicit bond fragments and their aggregates."""

import argparse
import json
from pathlib import Path

from matterweave import Cell,State,cluster_ids,fragment_ids,aggregate_ids
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,help='native JSON run input')
    parser.add_argument('--bonds',type=Path,help='JSON array of two-ID active bond rows')
    parser.add_argument('--cutoff',type=float,default=.8)
    parser.add_argument('--ids',type=int,nargs='+')
    parser.add_argument('--images',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.input:state=read_run(args.input).state;bonds=()
    else:
        positions=((1.,1.,1.),(1.7,1.,1.),(2.4,1.,1.),(4.,1.,1.),(4.7,1.,1.),(7.,1.,1.),(8.5,1.,1.))
        state=State((29,17,41,83,97,109,131),(1.,)*7,positions,((0.,)*3,)*7,Cell((12.,)*3));bonds=((41,83),(97,131))
    if args.bonds:bonds=json.loads(args.bonds.read_text())
    result=dict(ids=tuple(state.ids),bonds=bonds,
        clusters=cluster_ids(state,args.cutoff,ids=args.ids,images=args.images),
        fragments=fragment_ids(state,bonds,ids=args.ids),
        fragments_with_singletons=fragment_ids(state,bonds,ids=args.ids,single=True),
        aggregates=aggregate_ids(state,args.cutoff,bonds,ids=args.ids,images=args.images))
    text=json.dumps(result,indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

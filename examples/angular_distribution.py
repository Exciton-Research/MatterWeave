#!/usr/bin/env python3
"""Measure angular PDFs in a right triangle or native JSON coordinates."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,angular_distribution
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--cutoff',type=float,default=2.);parser.add_argument('--bins',type=int,default=12);parser.add_argument('--ordinate',choices=('degree','radian','cosine'),default='degree');parser.add_argument('--ids',help='comma-separated particle IDs');parser.add_argument('--images',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:state=State((17,23,41),(1.,)*3,((0.,0.,0.),(1.,0.,0.),(0.,1.,0.)),((0.,)*3,)*3,types=(1,2,3))
    ids=None if args.ids is None else tuple(int(value) for value in args.ids.split(',') if value);result=angular_distribution(state,args.cutoff,bins=args.bins,ordinate=args.ordinate,ids=ids,images=args.images);text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

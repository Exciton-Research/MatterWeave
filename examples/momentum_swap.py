#!/usr/bin/env python3
"""Exchange a velocity component between positive and negative reservoirs."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,momentum_swap
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--axis',choices=('x','y','z'),default='z');parser.add_argument('--velocity-axis',choices=('x','y','z'),default='x');parser.add_argument('--bins',type=int,default=4);parser.add_argument('--swaps',type=int,default=1);parser.add_argument('--target',type=float);parser.add_argument('--ids',nargs='+',type=int);parser.add_argument('--out',type=Path);args=parser.parse_args();state=read_run(args.input).state if args.input else State((0,1,2,3),(1.,2.,3.,4.),((.2,.2,.2),(.8,.8,.8),(4.2,4.2,4.2),(4.8,4.8,4.8)),((.3,.1,0.),(.4,.2,0.),(-.1,0.,0.),(-.2,.1,0.)),Cell((8.,)*3));text=json.dumps(asdict(momentum_swap(state,args.velocity_axis,args.axis,args.bins,swaps=args.swaps,target=args.target,ids=args.ids)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

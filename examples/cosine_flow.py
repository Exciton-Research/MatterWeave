#!/usr/bin/env python3
"""Measure cosine-flow bias and optionally convert amplitude to viscosity."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,cosine_flow_kinetics,cosine_viscosity
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--ids',nargs='+',type=int);parser.add_argument('--acceleration',type=float);parser.add_argument('--density',type=float);parser.add_argument('--conversion',type=float,default=1.);parser.add_argument('--out',type=Path);args=parser.parse_args();state=read_run(args.input).state if args.input else State(tuple(range(4)),(1.,)*4,tuple((1.,1.,z) for z in (0.,2.,4.,6.)),((2.,1.,0.),(0.,1.,0.),(-2.,1.,0.),(0.,1.,0.)),Cell((8.,)*3));flow=cosine_flow_kinetics(state,ids=args.ids);result=asdict(flow)
    if args.acceleration is not None:
        if args.density is None:parser.error('--acceleration requires --density')
        result['viscosity']=cosine_viscosity(flow.amplitude,args.acceleration,args.density,state.cell.lengths[2],conversion=args.conversion)
    text=json.dumps(result,indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

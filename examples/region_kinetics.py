#!/usr/bin/env python3
"""Analyze or rescale particles currently inside a geometric region."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,BlockRegion,region_kinetics,rescale_region_temperature
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--target',type=float);parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,)*4,tuple((float(i),0.,0.) for i in range(4)),((.1,.2,.3),)*4);region=BlockRegion((0.,2.,-1.,1.,-1.,1.));result=region_kinetics(state,region) if args.target is None else rescale_region_temperature(state,region,args.target);text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

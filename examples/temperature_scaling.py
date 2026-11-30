#!/usr/bin/env python3
"""Set a snapshot's translational temperature while optionally retaining drift."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,temperature_rescaling
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--target',type=float,default=1.);parser.add_argument('--remove-com',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State((0,1),(1.,1.),((0.,)*3,)*2,((1.,0.,0.),(-1.,0.,0.)))
    text=json.dumps(asdict(temperature_rescaling(state,args.target,remove_com=args.remove_com)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

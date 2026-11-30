#!/usr/bin/env python3
"""Apply one scalar heat impulse and report its energy and momentum change."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,heat_exchange,heat_rate_exchange
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);choice=parser.add_mutually_exclusive_group();choice.add_argument('--energy',type=float);choice.add_argument('--rate',type=float);parser.add_argument('--dt',type=float,default=.001);parser.add_argument('--every',type=int,default=1);parser.add_argument('--ids',nargs='+',type=int);parser.add_argument('--dimension',type=int,default=3);parser.add_argument('--out',type=Path);args=parser.parse_args();state=read_run(args.input).state if args.input else State((0,1),(1.,3.),((1.,1.,1.),(2.,1.,1.)),((.1,.02,0.),(-.1,-.02,0.)),Cell((8.,)*3));options=dict(ids=args.ids,dimension=args.dimension);result=heat_rate_exchange(state,args.rate,args.dt,every=args.every,**options) if args.rate is not None else heat_exchange(state,.001 if args.energy is None else args.energy,**options);text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Apply explicit atom-style heat fields and compare requested/measured heat."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,particle_heat_exchange,particle_heat_rate_exchange
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);choice=parser.add_mutually_exclusive_group();choice.add_argument('--energies',nargs='+',type=float);choice.add_argument('--rates',nargs='+',type=float);parser.add_argument('--dt',type=float,default=.001);parser.add_argument('--every',type=int,default=1);parser.add_argument('--ids',nargs='+',type=int);parser.add_argument('--out',type=Path);args=parser.parse_args();state=read_run(args.input).state if args.input else State((0,1),(1.,)*2,((1.,1.,1.),(2.,1.,1.)),((1.,0.,0.),(-1.,0.,0.)),Cell((8.,)*3));r=particle_heat_rate_exchange(state,args.rates,args.dt,every=args.every,ids=args.ids) if args.rates is not None else particle_heat_exchange(state,args.energies if args.energies is not None else tuple(3. if i==0 else 0. for i in range(len(state.ids))),ids=args.ids);text=json.dumps(asdict(r),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

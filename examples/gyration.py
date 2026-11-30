#!/usr/bin/env python3
"""Measure mass centers and shape in an axis cloud or native JSON state."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,gyration,center_of_mass_velocity
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--ids',help='comma-separated particle IDs');parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:
        positions=tuple(tuple(sign*length if k==axis else 0. for k in range(3)) for axis,length in enumerate((1.,2.,3.)) for sign in (-1.,1.));state=State(range(6),(1.,)*6,positions,((0.,)*3,)*6)
    ids=None if args.ids is None else tuple(int(value) for value in args.ids.split(',') if value);result=gyration(state,ids=ids);text=json.dumps(dict(gyration=asdict(result),velocity=center_of_mass_velocity(state,ids=ids)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

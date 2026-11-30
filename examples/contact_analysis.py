#!/usr/bin/env python3
"""Analyze sphere contacts and removal waves in a core/chain or JSON state."""

import argparse
from dataclasses import asdict
import json
from math import sqrt
from pathlib import Path

from matterweave import State,contact_numbers,rattler_analysis
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--minimum-contacts',type=int,default=2);parser.add_argument('--cutoff',type=float);parser.add_argument('--max-iterations',type=int);parser.add_argument('--images',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.input:state=read_run(args.input).state
    else:state=State(range(5),(1.,)*5,((0.,0.,0.),(.8,0.,0.),(.4,sqrt(3)*.4,0.),(1.6,0.,0.),(2.4,0.,0.)),((0.,)*3,)*5,radii=(.5,)*5)
    result=rattler_analysis(state,args.minimum_contacts,cutoff=args.cutoff,max_iterations=args.max_iterations,images=args.images);output=dict(rattlers=asdict(result),removed=result.count,survivors=result.survivors)
    if state.radii is not None:output['contacts']=contact_numbers(state,images=args.images)
    text=json.dumps(output,indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Analyze geometric fabric or explicit normal and tangential force samples."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import fabric_tensors,contact_fabric
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--cutoff',type=float);parser.add_argument('--images',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.input:result=contact_fabric(read_run(args.input).state,cutoff=args.cutoff,images=args.images)
    else:result=fabric_tensors(((1.,0.,0.),(0.,2.,0.),(0.,0.,3.)),attributes=('contact','branch','force/normal','force/tangential'),normal_forces=(1.,2.,3.),tangential_forces=(.1,.2,.3))
    text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

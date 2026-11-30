#!/usr/bin/env python3
"""Derive chunks from types or explicit owner properties and analyze their kinetics."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,property_chunks,chunk_kinetics
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--values',nargs='+',type=float);parser.add_argument('--compress',action='store_true');parser.add_argument('--limit',type=int);parser.add_argument('--limit-order',choices=('before','after'),default='after');parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State(range(4),(1.,)*4,((0.,)*3,)*4,((.1,.2,.3),)*4,types=(1,3,1,3));bins=property_chunks(s,args.values,compress=args.compress,limit=args.limit,limit_order=args.limit_order);kinetics=chunk_kinetics(s,bins.assignments,chunks=bins.labels);text=json.dumps(dict(bins=asdict(bins),kinetics=asdict(kinetics)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

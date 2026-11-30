#!/usr/bin/env python3
"""Remove selected chunk momentum from a JSON state or a four-owner example."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,chunk_momentum_correction
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--angular',action='store_true');parser.add_argument('--rescale',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State(range(4),(1.,2.,3.,4.),((1.,1.,1.),(2.,1.,1.),(1.,3.,1.),(2.,3.,1.)),((.2,.3,.1),(-.1,.2,.3),(.4,.1,-.2),(.1,-.3,.2)));rank={pid:i for i,pid in enumerate(sorted(s.ids))};labels=tuple(1+rank[pid]//2 for pid in s.ids);result=chunk_momentum_correction(s,labels,angular=args.angular,rescale=args.rescale);text=json.dumps(dict(chunks=[asdict(c) for c in result.chunks],velocities=result.state.velocities),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

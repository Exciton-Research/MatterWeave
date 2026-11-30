#!/usr/bin/env python3
"""Compare chunk references with an analytic free-flight endpoint snapshot."""

import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path

from matterweave import State,ChunkReference,chunk_reference,chunk_correlations
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--dt',type=float,default=.001);parser.add_argument('--reference',type=Path);parser.add_argument('--save-reference',type=Path);parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,2.,3.,4.),((0.,0.,0.),(1.,0.,0.),(0.,2.,0.),(0.,3.,0.)),((.1,.2,.3),(.2,.1,.3),(-.1,-.2,0.),(-.2,-.1,0.)));rank={pid:i for i,pid in enumerate(sorted(state.ids))};labels=tuple(1+rank[pid]//2 for pid in state.ids);reference=ChunkReference.from_dict(json.loads(args.reference.read_text())) if args.reference else chunk_reference(state,labels)
    if args.save_reference:args.save_reference.write_text(json.dumps(reference.to_dict(),indent=2)+'\n')
    current=replace(state,positions=tuple(tuple(x+args.dt*v for x,v in zip(row,velocity)) for row,velocity in zip(state.positions,state.velocities)),step=state.step+1);text=json.dumps(asdict(chunk_correlations(current,labels,reference)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

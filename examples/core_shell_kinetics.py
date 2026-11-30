#!/usr/bin/env python3
"""Measure pair-center temperature and optionally rescale it without internal cooling."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,core_shell_kinetics,core_shell_temperature_rescaling
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--pair',nargs=2,type=int,action='append');parser.add_argument('--target',type=float);parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State(range(4),(1.,2.,3.,4.),((2.,2.,2.),(3.,2.5,2.),(2.5,3.5,2.25),(4.25,3.,2.75)),((.03,.02,.01),(-.01,.03,.02),(.02,-.02,.01),(-.03,-.01,-.02)),Cell((8.,)*3));ids=tuple(sorted(s.ids));pairs=tuple(map(tuple,args.pair)) if args.pair is not None else tuple(zip(ids[::2],ids[1::2]));result=dict(kinetics=asdict(core_shell_kinetics(s,pairs)))
    if args.target is not None:
        corrected=core_shell_temperature_rescaling(s,pairs,args.target);result.update(target=corrected.target,factor=corrected.factor,after=asdict(corrected.after),rescaled_velocities=corrected.state.velocities)
    text=json.dumps(result,indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

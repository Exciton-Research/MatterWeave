#!/usr/bin/env python3
"""Capture particle origins and measure a directional displacement restraint."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from matterweave import State,Cell,ParticleSprings,evaluate
from matterweave.native import potential_spec
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--stiffness',type=float,default=.4);parser.add_argument('--shift',type=float,default=.1);parser.add_argument('--direction',default='xz');parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State(range(4),(1.,2.,3.,4.),((2.,2.,2.),(3.,2.5,2.),(2.5,3.5,2.25),(4.25,3.,2.75)),((0.,)*3,)*4,Cell((8.,)*3));model=ParticleSprings.from_state(s,stiffness=args.stiffness,direction=args.direction,virial_mode='position');current=replace(s,positions=tuple((x+args.shift,y+args.shift,z+args.shift) for x,y,z in s.positions));result=evaluate(current,(model,),virial=True);text=json.dumps(dict(model=potential_spec(model),energy=result.energy,forces=result.forces,virial=result.virial,virial_lower=result.virial_lower),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

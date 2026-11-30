#!/usr/bin/env python3
"""Measure a radial spring coupling two unwrapped group mass centers."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,GroupSpring,evaluate
from matterweave.native import potential_spec
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--stiffness',type=float,default=.4);parser.add_argument('--rest-length',type=float,default=.8);parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State(range(4),(1.,2.,3.,4.),((2.,2.,2.),(3.,2.5,2.),(2.5,3.5,2.25),(4.25,3.,2.75)),((0.,)*3,)*4,Cell((8.,)*3));ids=tuple(sorted(s.ids));model=GroupSpring(args.stiffness,(.1,None,.2),args.rest_length,ids[:len(ids)//2],ids[len(ids)//2:],'position');result=evaluate(s,(model,),virial=True);text=json.dumps(dict(model=potential_spec(model),response=asdict(model.response(s)),energy=result.energy,forces=result.forces,virial=result.virial,virial_lower=result.virial_lower),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

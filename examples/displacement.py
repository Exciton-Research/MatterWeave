#!/usr/bin/env python3
"""Translate, ramp, randomize or rotate a snapshot's configuration."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,translate_particles,displace_ramp,displace_random,rotate_particles
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--style',choices=('move','ramp','random','rotate'),default='move');parser.add_argument('--seed',type=int,default=81797);parser.add_argument('--angle',type=float,default=.37);parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State(range(4),(1.,)*4,((0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)),((0.,)*3,)*4)
    if args.style=='move':result=translate_particles(state,(.25,-.5,.75))
    elif args.style=='ramp':result=displace_ramp(state,'x',(-.1,.2),'y',(0.,1.))
    elif args.style=='random':result=displace_random(state,(.1,.2,.3),args.seed)
    else:result=rotate_particles(state,(1.,2.,3.),args.angle)
    text=json.dumps(asdict(result),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

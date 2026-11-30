#!/usr/bin/env python3
"""Measure kinetic motion after removing a prescribed linear velocity field."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,kinetic_analysis,ramp_velocity_bias,deformation_velocity_bias
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--mode',choices=('ramp','deform'),default='ramp');parser.add_argument('--out',type=Path);args=parser.parse_args()
    state=read_run(args.input).state if args.input else State((0,1),(1.,1.),((1.,1.,1.),(2.,3.,1.)),((.1,0.,0.),(.3,0.,0.)),Cell((8.,)*3))
    bias=ramp_velocity_bias(state,'x',(0.,.4),'y',(0.,4.)) if args.mode=='ramp' else deformation_velocity_bias(state,(0.,0.,0.,.8,0.,0.))
    text=json.dumps(dict(bias=bias,kinetics=asdict(kinetic_analysis(state,bias=bias))),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Compare unwrapped positions and velocities with an explicit reference state."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from matterweave import (State,displacements,mean_squared_displacement,
    non_gaussian_displacement,velocity_autocorrelation,DisplacementTracker)
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--reference',type=Path);parser.add_argument('--remove-com',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.reference and not args.input:parser.error('--reference requires --input')
    if args.input:
        current=read_run(args.input).state;reference=read_run(args.reference).state if args.reference else current
    else:
        reference=State((17,23),(1.,2.),((0.,)*3,)*2,((1.,0.,0.),(0.,2.,0.)));current=replace(reference,positions=((1.,0.,0.),(0.,2.,0.)),velocities=((-1.,0.,0.),(0.,-2.,0.)))
    tracker=DisplacementTracker.capture(reference,remove_com=args.remove_com,average=True);tracker,_=tracker.sample(reference);tracker,average=tracker.sample(current);result=dict(ids=current.ids,displacements=displacements(current,reference,remove_com=args.remove_com).rows,msd=mean_squared_displacement(current,reference,remove_com=args.remove_com),non_gaussian=non_gaussian_displacement(current,reference,remove_com=args.remove_com),vacf=velocity_autocorrelation(current,reference,remove_com=args.remove_com),running_msd=average,running_reference=tracker.to_dict());text=json.dumps(result,indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

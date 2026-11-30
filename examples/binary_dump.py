#!/usr/bin/env python3
"""Inspect a binary custom frame and its retained source metadata."""

import argparse
import json
from pathlib import Path

from matterweave import read_lammps_binary_dump


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).resolve().parents[1]/'benchmarks/results/binary-dump/point-orthogonal-False/unwrapped.bin');parser.add_argument('--frame',type=int,default=4);parser.add_argument('--out',type=Path);args=parser.parse_args();data=read_lammps_binary_dump(args.input,frame=args.frame);s=data.state;h=data.header;text=json.dumps(dict(step=s.step,atoms=len(s.ids),columns=h.columns,units=h.units,time=h.time,endian=h.endian,positions=s.positions,velocities=s.velocities,cell=s.cell.vectors),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

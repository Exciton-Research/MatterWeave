#!/usr/bin/env python3
"""Export native frames to an exclusive full-precision binary custom trajectory."""

import argparse
import json
from pathlib import Path

from matterweave import write_lammps_binary_dump,iter_lammps_binary_dump
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path,required=True);parser.add_argument('--endian',choices=('little','big'),default='little');args=parser.parse_args();run=read_run(args.input);s=run.state;frames=periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True);write_lammps_binary_dump(args.out,frames,endian=args.endian);decoded=tuple(iter_lammps_binary_dump(args.out));print(json.dumps(dict(file=str(args.out),frames=len(decoded),steps=[d.state.step for d in decoded],columns=decoded[-1].header.columns,endian=decoded[-1].header.endian),indent=2))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Write a zero-force trajectory and its explicit cutoff neighbor observations."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from matterweave import ExtendedXYZWriter,ZeroPair
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path,required=True);parser.add_argument('--neighbors',type=Path);args=parser.parse_args();run=read_run(args.input);s=run.state;model=next(p for p in run.potentials if isinstance(p,ZeroPair));rows=[]
    with ExtendedXYZWriter(args.out) as writer:
        for frame in periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True):
            writer.write(frame)
            if args.neighbors:rows.append(dict(step=frame.step,neighbors=[row._asdict() for row in model.neighbors(replace(s,positions=frame.positions,velocities=frame.velocities,step=frame.step))]))
    if args.neighbors:args.neighbors.write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Advance an explicitly mapped GRO system and export its centers/velocities."""

import argparse
from pathlib import Path
from matterweave import GROWriter
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();run=read_run(args.input);state=run.state
    frames=periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,potentials=run.potentials,dt=run.dt,steps=run.steps)
    with GROWriter(args.out,type_names={1:'C',2:'H'}) as writer:
        for frame in frames:writer.write(frame)


if __name__=='__main__':main()

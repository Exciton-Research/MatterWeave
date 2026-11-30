#!/usr/bin/env python3
"""Write the fixed-cell example as a bounded PDB coordinate ensemble."""

import argparse
from pathlib import Path

from matterweave import PDBWriter
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();run=read_run(args.input);state=run.state
    frames=periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True)
    with PDBWriter(args.out,type_elements={1:'C',2:'H'}) as writer:
        for frame in frames:writer.write(frame)


if __name__=='__main__':main()

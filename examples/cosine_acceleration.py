#!/usr/bin/env python3
"""Run a cosine-driven trajectory and report its final profile."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import cosine_flow_kinetics,velocity_verlet
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);state=list(velocity_verlet(run.state,run.potentials,run.dt,run.steps))[-1][0];text=json.dumps(dict(step=state.step,positions=state.positions,velocities=state.velocities,kinetic_energy=state.kinetic_energy,profile=asdict(cosine_flow_kinetics(state))),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

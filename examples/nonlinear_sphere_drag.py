#!/usr/bin/env python3
"""Run moving-fluid sphere drag and report slip force and relative dissipation."""

import argparse
import json
from pathlib import Path

from matterweave import velocity_verlet
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);state=list(velocity_verlet(run.state,run.potentials,run.dt,run.steps))[-1][0];model=run.potentials[0];text=json.dumps(dict(step=state.step,velocities=state.velocities,forces=model.evaluate(state).forces,reynolds=model.reynolds_numbers(state),relative_dissipation=model.dissipation_rate(state)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

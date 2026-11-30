#!/usr/bin/env python3
"""Relax spring centers with a fixed group-translation subspace."""

import argparse
import json
from pathlib import Path

from matterweave import minimize,evaluate
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);result=minimize(run.state,run.potentials,run.minimize);reaction=evaluate(result.state,run.potentials[:-1]);text=json.dumps(dict(positions=result.state.positions,velocities=result.state.velocities,step=result.state.step,energy=result.evaluation.energy,restricted_force_norm=result.force_norm,projected_forces=result.evaluation.forces,unprojected_forces=reaction.forces,iterations=result.iterations,evaluations=result.evaluations,reason=result.reason),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

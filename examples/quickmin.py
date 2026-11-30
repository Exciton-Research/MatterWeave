#!/usr/bin/env python3
"""Relax an unequal-stiffness spring system with QuickMin damped dynamics."""

import argparse
import json
from pathlib import Path

from matterweave import minimize
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);result=minimize(run.state,run.potentials,run.minimize);text=json.dumps(dict(method=run.minimize.method,minimizer_dt=run.minimize.dt,positions=result.state.positions,velocities=result.state.velocities,energy=result.evaluation.energy,force_norm=result.force_norm,iterations=result.iterations,evaluations=result.evaluations,reason=result.reason),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Relax restricted springs with safeguarded quadratic interpolation."""

import argparse
import json
from pathlib import Path

from matterweave import minimize
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);result=minimize(run.state,run.potentials,run.minimize);text=json.dumps(dict(method=run.minimize.method,norm=run.minimize.norm,line_search=run.minimize.line_search,positions=result.state.positions,force_norm=result.force_norm,energy=result.evaluation.energy,iterations=result.iterations,evaluations=result.evaluations,reason=result.reason),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

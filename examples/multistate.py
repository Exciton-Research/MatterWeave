#!/usr/bin/env python3
"""Solve an exactly enumerable three-state MBAR example without optional packages."""

import argparse
from dataclasses import asdict
import json
from math import log
from pathlib import Path

from matterweave import multistate_free_energy


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();weights=((1,2,1),(2,1,3),(3,3,1));samples=tuple(x for row in weights for x,count in enumerate(row) for _ in range(count));matrix=tuple(tuple(-log(row[x]) for x in samples) for row in weights);counts=tuple(sum(row) for row in weights);result=multistate_free_energy(matrix,counts,temperature=.7);args.out.write_text(json.dumps(dict(result=asdict(result),analytic_reduced=tuple(-log(count/counts[0]) for count in counts)),indent=2)+'\n')


if __name__=='__main__':main()

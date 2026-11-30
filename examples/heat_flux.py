#!/usr/bin/env python3
"""Contract particle energy/stress fields into an extensive heat current."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matterweave import State,Cell,heat_flux
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--fields',type=Path);parser.add_argument('--out',type=Path);args=parser.parse_args();s=read_run(args.input).state if args.input else State((0,1),(2.,3.),((1.,1.,1.),(2.2,1.,1.)),((1.,2.,0.),(-1.,0.,2.)),Cell((8.,)*3));options=json.loads(args.fields.read_text()) if args.fields else {}
    if not isinstance(options,dict):parser.error('fields file must contain an object of heat_flux arguments')
    result=heat_flux(s,**options);text=json.dumps(dict(asdict(result),vector=result.vector),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

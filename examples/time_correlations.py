#!/usr/bin/env python3
"""Correlate sampled currents, integrate them and optionally scale conductivity."""

import argparse
from dataclasses import asdict
import json
from math import cos,sin
from pathlib import Path

from matterweave import time_correlations,correlation_integral,green_kubo_conductivity


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--pairs',choices=('auto','upper','lower','auto/upper','auto/lower','full','first'),default='auto');parser.add_argument('--max-lag',type=int);parser.add_argument('--sample-interval',type=float,default=.1);parser.add_argument('--demean',action='store_true');parser.add_argument('--temperature',type=float);parser.add_argument('--volume',type=float);parser.add_argument('--boltzmann',type=float,default=1.);parser.add_argument('--dimension',type=int,choices=(2,3),default=3);parser.add_argument('--density-flux',action='store_true');parser.add_argument('--out',type=Path);args=parser.parse_args();rows=json.loads(args.input.read_text()) if args.input else tuple((cos(.1*i),sin(.1*i),cos(.2*i)) for i in range(101))
    if not isinstance(rows,(tuple,list)) or not rows:parser.error('input must contain a nonempty JSON list of samples')
    if (args.temperature is None)!=(args.volume is None):parser.error('conductivity needs both temperature and volume')
    lag=min(100,len(rows)-1) if args.max_lag is None else args.max_lag;correlation=time_correlations(rows,max_lag=lag,pairs=args.pairs,sample_interval=args.sample_interval,demean=args.demean)
    if not all(correlation.counts):parser.error('integration requires max-lag below the number of samples')
    result=dict(correlation=asdict(correlation),integral=asdict(correlation_integral(correlation)))
    if args.temperature is not None:result['conductivity']=asdict(green_kubo_conductivity(correlation,args.temperature,args.volume,boltzmann=args.boltzmann,extensive=not args.density_flux,dimension=args.dimension))
    text=json.dumps(result,indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()

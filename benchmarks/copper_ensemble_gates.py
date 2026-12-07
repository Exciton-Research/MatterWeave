#!/usr/bin/env python3
"""Run the eight deterministic implementation gates for the fresh Cu cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_ensemble as cohort
from benchmarks.research_followup import digest,write_json


def run(out,lmp,workers):
    p=json.loads(cohort.PROTOCOL.read_text());out.mkdir(parents=True,exist_ok=False)
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(cohort.prior.gate,str(out),str(lammps_potentials()),str(lmp),p,
            dict(name=model+'-864',model=model,side=p['side']),target,ensemble)
            for model in p['models'] for target in p['temperatures_K'] for ensemble in ('NPT','NVT')]
        for future in as_completed(futures):
            records.append(future.result());print('Passed',records[-1]['campaign'],records[-1]['target'],records[-1]['ensemble'],flush=True)
    report=dict(passed=all(r['passed'] for r in records),cases=records,protocol_sha256=digest(cohort.PROTOCOL),
        program_sha256=digest(__file__),reference_helper_sha256=digest(cohort.ROOT/'benchmarks/copper_path.py'),
        runtime_sha256={str(f.relative_to(cohort.ROOT)):digest(f) for f in sorted((cohort.ROOT/'matterweave').glob('*.py'))},
        lammps_sha256=digest(lmp),scope='Eight 80-step NPT/Nose-Hoover-NVT same-state implementation controls, two models at 300 and 600 K, fixed 1e-8 field limit and exact native checkpoint continuation. Not production parents or an ensemble-sampling bound.')
    write_json(out/'results.json',report);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--lmp',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();run(args.out.resolve(),args.lmp.resolve(),args.workers)

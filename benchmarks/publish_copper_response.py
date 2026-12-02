#!/usr/bin/env python3
"""Publish and reanalyze every original targeted-response observation."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.copper_response import ROOT,PROTOCOL,cases
from benchmarks.copper_response_analysis import analyze
from benchmarks.copper_stress_conventions import analyze as analyze_stress
from benchmarks.research_followup import digest,write_json


def original_bytes(path):
    return gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes()


def publish(source,dest):
    if (dest/'evidence.json').exists():raise ValueError('published observations already exist')
    collection=json.loads((source/'collection.json').read_text())
    expected_names=sorted(c['name'] for c in cases(json.loads(PROTOCOL.read_text())))
    if collection['planned']!=120 or collection['failed'] or sorted(c['name'] for c in collection['cases'])!=expected_names or any(
            c['status']!='completed' for c in collection['cases']):raise ValueError('publish only the complete cohort')
    oracle=json.loads((source/'oracle.json').read_text())
    if not oracle['passed'] or oracle['configurations']!=72:raise ValueError('all 72 frozen-configuration gates required')
    dest.mkdir(parents=True,exist_ok=True)
    artifacts={};storage={}
    for name in ('environment.json','collection.json','analysis.json','summary.json','oracle.json'):
        shutil.copyfile(source/name,dest/name);artifacts[name]=digest(source/name)
    if (source/'supplementary-execution.json').exists():
        shutil.copyfile(source/'supplementary-execution.json',dest/'supplementary-execution.json')
        artifacts['supplementary-execution.json']=digest(source/'supplementary-execution.json')
    for subtree in ('raw','case-analysis','oracle'):
        for path in sorted((source/subtree).rglob('*')):
            if not path.is_file():continue
            relative=path.relative_to(source);target=dest/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():raise ValueError('refuse to replace an archived observation: '+str(relative))
            # Preserve original bytes and hashes; reduce large text evidence only.
            if path.suffix in ('.data','.txt'):
                target=target.with_name(target.name+'.gz')
                target.write_bytes(gzip.compress(path.read_bytes(),mtime=0));storage[str(relative)]=str(target.relative_to(dest))
            else:shutil.copyfile(path,target)
            artifacts[str(relative)]=digest(path)
    write_json(dest/'protocol.json',json.loads(PROTOCOL.read_text()));artifacts['protocol.json']=digest(dest/'protocol.json')
    write_json(dest/'evidence.json',dict(artifacts=artifacts,storage=storage,publisher_sha256=digest(__file__),
        origin='All 120 declared matched run pairs and all 72 static source-curvature configurations. Original text bytes verified after lossless decompression.',
        original_failures='Local sandbox worker-socket failure occurred before any run. Retry used the unchanged frozen collector and settings. No scientific case was omitted.'))
    return verify(dest)


def verify(dest):
    evidence=json.loads((dest/'evidence.json').read_text())
    for relative,expected in evidence['artifacts'].items():
        stored=evidence['storage'].get(relative,relative);path=dest/stored
        payload=gzip.decompress(path.read_bytes()) if stored!=relative else path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError('archived original differs: '+relative)
    saved=json.loads((dest/'analysis.json').read_text());recomputed=analyze(dest,write=False)
    if saved!=recomputed:raise ValueError('exact analysis reproduction differs')
    stress=json.loads((dest/'stress-conventions.json').read_text())
    with TemporaryDirectory(prefix='copper-stress-reanalysis-') as temporary:
        if analyze_stress(Path(temporary)/'stress.json')!=stress:
            raise ValueError('same-state stress analysis reproduction differs')
    previous=json.loads((ROOT/'benchmarks/results/copper-path/analysis.json').read_text())
    for row in stress['paths']:
        primary=next(r for r in previous['paths'] if r['campaign']==row['campaign'] and r['engine']==row['engine'])['components']['C44']
        if primary!=row['cauchy']:raise ValueError('original Cauchy inference changed')
    for name,entry in saved['cases'].items():
        if hashlib.sha256(gzip.decompress((dest/entry['path']).read_bytes())).hexdigest()!=entry['decompressed_sha256']:
            raise ValueError('saved case analysis differs: '+name)
    env=json.loads((dest/'environment.json').read_text())
    if (dest/'supplementary-execution.json').exists():
        supplemental=json.loads((dest/'supplementary-execution.json').read_text())
        if supplemental['status']!='completed' or supplemental['coordinator_sha256']!=digest(ROOT/'benchmarks/copper_response_supplement.py') or supplemental['environment_sha256']!=digest(dest/'environment.json'):
            raise ValueError('supplementary execution differs')
        if len(supplemental['results'])!=8 or any(r['status']!='completed' or
                r['receipt_sha256']!=digest(dest/'raw'/r['name']/'complete.json') for r in supplemental['results']):
            raise ValueError('supplementary case receipts differ')
    for name,expected in {**env['dependencies'],**env['runtime_sha256']}.items():
        if digest(ROOT/name)!=expected:raise ValueError('frozen producer changed: '+name)
    matrices=json.loads((ROOT/'benchmarks/results/copper-path-validation/validation.json').read_text())
    validated_runtime={'matterweave/'+name:value for name,value in matrices['runtime_sha256'].items()}
    if not matrices['passed'] or validated_runtime!=env['runtime_sha256']:
        raise ValueError('production runtime differs from the four previously verified full test matrices')
    original_commit='6c36ee0'
    # Supplement the collector stamp with the full already committed helper chain.
    from benchmarks.copper_path import HELPERS
    helpers={name:digest(ROOT/name) for name in HELPERS}
    for name in helpers:
        if subprocess.check_output(['git','show',original_commit+':'+name],cwd=ROOT)!=(ROOT/name).read_bytes():
            raise ValueError('supplementary producer helper differs from pre-production commit: '+name)
    oracle=json.loads((dest/'oracle.json').read_text())
    if not oracle['passed'] or oracle['configurations']!=72 or len(oracle['results'])!=72 or any(not r['passed'] for r in oracle['results']):
        raise ValueError('static source oracle incomplete')
    units=env['settings']['settings']['units'];increments={}
    for h in ('0.001','0.0003','0.0001','3e-05','1e-05'):
        shifts=[]
        for row in oracle['results']:
            with np.load(dest/'raw'/row['case']/'curvature-configurations.npz') as config:
                volume=float(np.prod(config['lengths']))
            shifts.append((row['native'][h]['curvature']-row['native']['0.0001']['curvature'])/volume*units['GPa_per_eV_per_A3'])
        increments[h]=dict(maximum_absolute_GPa=max(map(abs,shifts)),minimum_GPa=min(shifts),maximum_GPa=max(shifts))
    result=dict(passed=True,exact_reanalysis=True,matched_pairs=len(saved['cases']),original_artifacts=len(evidence['artifacts']),
        stress_exact_reanalysis=True,stress_report_sha256=digest(dest/'stress-conventions.json'),
        maximum_initial_state_difference=saved['maximum_initial_state_difference'],
        recorded_time_ns_per_engine=19.2,exact_prefix_pairs=len(saved['prefixes']),replayed_prefix_ns_per_engine=7.296,
        independent_new_parents=0,parents_reused=24,static_source_configurations=72,
        maximum_source_curvature_difference_GPa=max(abs(r['difference_GPa']) for r in oracle['results']),increment_sensitivity=increments,
        frozen_producer_commit=original_commit,supplementary_helpers_sha256=helpers,runtime_sha256=env['runtime_sha256'],
        previous_full_runtime_validation_sha256=digest(ROOT/'benchmarks/results/copper-path-validation/validation.json'),
        evidence_sha256=digest(dest/'evidence.json'),analysis_sha256=digest(dest/'analysis.json'),verifier_sha256=digest(__file__),
        note='Earlier complete matrices are reused only for the identical 310 runtime modules. New benchmark/analysis tests have separate receipts. Finite-sampling and finite-strain discrepancies remain results, not publication filters.')
    write_json(dest/'verification.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path)
    parser.add_argument('--dest',type=Path,default=ROOT/'benchmarks/results/copper-response');parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if not args.verify and not args.source:parser.error('--source required for publication')
    r=verify(args.dest.resolve()) if args.verify else publish(args.source.resolve(),args.dest.resolve())
    print('Verified',r['matched_pairs'],'matched pairs and',r['static_source_configurations'],'source configurations')

#!/usr/bin/env python3
"""Curate complete copper follow-up observations, controls and recorded movies."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from benchmarks.copper_path import PROTOCOL,BASELINE,ROOT,cases
from benchmarks.copper_path_analysis import analyze,HELPERS
from benchmarks.publish_copper_confirmation import copy_original,original_digest
from benchmarks.research_followup import digest,write_json


def check_artifacts(out,artifacts):
    for name,expected in artifacts.items():
        if digest(out/name)!=expected:raise ValueError('changed archive artifact: '+name)


def title(metadata):
    c=metadata['case'];load='unstrained cell' if c.get('response')=='prestress' else f"xy shear {c['amount']:+g}"
    return f"FCC Cu | {c['particles']} atoms | {c['target']} K | {load} | V{c['reference_temperature']} | NVT"


def check_gates(out,environment,p):
    recorded=json.loads((out/'gates/environment.json').read_text())
    if (recorded['runtime_sha256']!=environment['runtime_sha256'] or
        recorded['lammps_sha256']!=environment['lammps_sha256'] or
        recorded['protocol_sha256']!=digest(PROTOCOL) or
        recorded['program_sha256']!=environment['dependencies']['benchmarks/copper_path.py']):
        raise ValueError('gate producer differs from production')
    rows=json.loads((out/'gates/results.json').read_text())['cases']
    expected={(c['name'],t,e) for c in p['robustness'] for t in (300,600) for e in ('NPT','NVT')}
    if len(rows)!=8 or {(r['campaign'],r['target'],r['ensemble']) for r in rows}!=expected:
        raise ValueError('all eight declared source controls are required')
    for r in rows:
        if not r['passed'] or not r['exact_restart'] or max(r['errors'].values())>1e-8 or r['momentum']>1e-10:
            raise ValueError('source gate failed')


def verify(out,baseline=BASELINE,write=True):
    evidence=json.loads((out/'evidence.json').read_text());check_artifacts(out,evidence['artifacts'])
    environment=json.loads((out/'environment.json').read_text());p=environment['settings']
    if digest(out/'protocol.json')!=digest(PROTOCOL) or p!=json.loads(PROTOCOL.read_text()):raise ValueError('protocol differs')
    report=json.loads((out/'analysis.json').read_text())
    if analyze(out,baseline,write=False)!=report:raise ValueError('complete scalar reanalysis differs')
    for entry in report['cases'].values():
        if hashlib.sha256(gzip.decompress((out/entry['path']).read_bytes())).hexdigest()!=entry['decompressed_sha256']:
            raise ValueError('case diagnostic differs')
    check_gates(out,environment,p)
    for name,expected in json.loads((out/'gate-original-sha256.json').read_text()).items():
        if Path(name).name!='dump' and original_digest(out/'gates'/name)!=expected:
            raise ValueError('original gate bytes differ: '+name)
    from matterweave_gui.trajectory import Trajectory
    from matterweave_gui.media import render_frame
    from matterweave.checkpoint import restart
    from PIL import Image
    import imageio_ffmpeg
    movies={}
    if {m.stem for m in out.glob('*.mp4')}!=set(p['recordings']):raise ValueError('recording cohort differs')
    for movie in sorted(out.glob('*.mp4')):
        receipt=json.loads(movie.with_suffix('.mp4.json').read_text());source=out/receipt['source'];trajectory=Trajectory(source)
        metadata=json.loads((source.parent/'run.json').read_text())
        expected_steps=list(trajectory.steps)
        if (receipt['trajectory_sha256']!=digest(source) or receipt['steps']!=expected_steps or
            receipt['frame_indices']!=list(range(len(trajectory))) or receipt['interpolation'] or
            receipt['title']!=title(metadata) or receipt['time_unit']!='ps' or receipt['dt']!=metadata['dt']):
            raise ValueError('movie source steps, volume label or time convention differs')
        decoder=imageio_ffmpeg.read_frames(str(movie));next(decoder);count=sum(1 for _ in decoder)
        if count!=len(trajectory):raise ValueError('decoded movie frame count differs')
        with Image.open(movie.with_suffix('.png')) as poster:
            if not np.array_equal(np.asarray(poster),np.asarray(render_frame(trajectory[-1],dt=receipt['dt'],title=receipt['title'],time_unit='ps'))):
                raise ValueError('poster differs from actual final frame')
        stream=restart(source.parent/'checkpoint.npz',steps=0)
        try:frame=next(stream)
        finally:stream.close()
        if frame.step!=expected_steps[-1] or not np.array_equal(frame.positions,np.asarray(trajectory[-1].positions)):
            raise ValueError('final coordinates differ from checkpoint')
        movies[movie.name]=dict(decoded_frames=count,physical_duration_ps=expected_steps[-1]*receipt['dt'],display_seconds=count/receipt['fps'])
    result=dict(passed=True,exact_reanalysis=True,artifacts=len(evidence['artifacts']),trajectories_per_engine=len(cases(p)),
        source_gates=8,movies=movies,baseline_evidence_sha256=digest(baseline/'evidence.json'),
        interpretation='Complete-cohort integrity and specified covariance-aware inference, without equilibration or general material-accuracy certification.')
    if write:write_json(out/'verification.json',result)
    return result


def publish(data,out,gates,baseline=BASELINE):
    original=json.loads((data/'analysis.json').read_text())
    if analyze(data,baseline,write=False)!=original:raise ValueError('original scalar reanalysis differs')
    out.mkdir(parents=True,exist_ok=False)
    for name in ('environment.json','primary-collection.json','robust_roots-collection.json','robust_branches-collection.json','analysis.json','summary.json'):
        shutil.copy2(data/name,out/name)
    shutil.copy2(PROTOCOL,out/'protocol.json');shutil.copytree(data/'case-analysis',out/'case-analysis')
    for c in cases(original['settings']):
        folder=data/'raw'/c['name']
        for source in sorted(folder.rglob('*')):
            if source.is_file():copy_original(source,out/'raw'/c['name']/source.relative_to(folder))
    gate_hashes={str(f.relative_to(gates)):digest(f) for f in sorted(gates.rglob('*')) if f.is_file()}
    for source in sorted(gates.rglob('*')):
        if source.is_file() and source.name!='dump':copy_original(source,out/'gates'/source.relative_to(gates))
    write_json(out/'gate-original-sha256.json',gate_hashes)
    from matterweave_gui.trajectory import Trajectory
    from matterweave_gui.media import export_movie,render_frame
    import PIL,imageio_ffmpeg
    write_json(out/'media-environment.json',dict(pillow=PIL.__version__,imageio_ffmpeg=imageio_ffmpeg.__version__,
        ffmpeg_sha256=digest(imageio_ffmpeg.get_ffmpeg_exe()),ffmpeg_version=imageio_ffmpeg.get_ffmpeg_version()))
    for name in original['settings']['recordings']:
        folder=out/'raw'/name;source=folder/'trajectory.dump.gz';m=json.loads((folder/'run.json').read_text());movie=out/(name+'.mp4')
        receipt=export_movie(source,movie,dt=m['dt'],fps=16,title=title(m),time_unit='ps')
        receipt['source']=str(source.relative_to(out));write_json(movie.with_suffix('.mp4.json'),receipt)
        render_frame(Trajectory(source)[-1],dt=m['dt'],title=title(m),time_unit='ps').save(movie.with_suffix('.png'))
    write_json(out/'evidence.json',dict(artifacts={str(f.relative_to(out)):digest(f) for f in sorted(out.rglob('*')) if f.is_file()},
        publisher_sha256=digest(__file__),analysis_sha256=digest(ROOT/'benchmarks/copper_path_analysis.py'),
        helper_sha256={h:digest(ROOT/h) for h in HELPERS},baseline=original['settings']['baseline'],
        storage='Every scalar and native final phase retained. Data and console screens are losslessly gzipped; original hashes apply after decompression. Baseline observations remain in copper-confirmation and are verified in full. Verbose gate dumps remain local with original hashes.'))
    return verify(out,baseline)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('kind',choices=('publish','verify'))
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--data',type=Path);parser.add_argument('--gates',type=Path)
    parser.add_argument('--baseline',type=Path,default=BASELINE);a=parser.parse_args()
    if a.kind=='publish':publish(a.data.resolve(),a.out.resolve(),a.gates.resolve(),a.baseline.resolve())
    else:verify(a.out.resolve(),a.baseline.resolve())

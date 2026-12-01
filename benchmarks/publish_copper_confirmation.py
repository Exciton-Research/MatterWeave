#!/usr/bin/env python3
"""Publish complete copper evidence with lossless compressed original inputs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

from benchmarks.copper_confirmation import ROOT, PROTOCOL, roots, branches
from benchmarks.copper_confirmation_analysis import analyze, verify_case
from benchmarks.research_followup import digest, write_json


def movie_title(metadata):
    case = metadata['case']
    title = f"FCC Cu | {case['particles']} atoms | {case['target']} K"
    if metadata['ensemble'] == 'NPT':
        return title+' | zero-pressure NPT'
    volume = case['reference_temperature'] if case['reference'] == 'cold_npt_volume' else case['target']
    return title+f" | xy shear {case['amount']:+g} | V{volume} | NVT"


def original_digest(path):
    if path.exists():
        return digest(path)
    compressed = path.with_name(path.name+'.gz')
    return hashlib.sha256(gzip.decompress(compressed.read_bytes())).hexdigest()


def copy_original(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.name in ('initial.json', 'system.data', 'screen.txt'):
        target.with_name(target.name+'.gz').write_bytes(gzip.compress(source.read_bytes(), mtime=0))
    else:
        shutil.copy2(source, target)


def verify_controls(folder, count):
    aggregate = json.loads((folder/'results.json').read_text())
    trials = []
    for path in sorted(folder.glob('*/result.json')):
        result = json.loads(path.read_text())
        for name, expected in result['source_sha256'].items():
            if original_digest(path.parent/name) != expected:
                raise ValueError('control original changed: '+str(path.parent/name))
        trials.append(result)
    canonical = lambda rows: sorted(json.dumps(row, sort_keys=True) for row in rows)
    if aggregate['planned'] != count or len(trials) != count or canonical(trials) != canonical(aggregate['cases']):
        raise ValueError('incomplete or inconsistent control trials')


def verify(out, write=True):
    evidence = json.loads((out/'evidence.json').read_text())
    for name, expected in evidence['artifacts'].items():
        if digest(out/name) != expected:
            raise ValueError('published artifact differs: '+name)
    original = json.loads((out/'analysis.json').read_text()); repeated = analyze(out, write=False)
    archived_protocol = json.loads((out/'protocol.json').read_text())
    environment = json.loads((out/'environment.json').read_text())
    if (digest(out/'protocol.json') != evidence['protocol_sha256'] or
            environment['protocol_sha256'] != evidence['protocol_sha256'] or
            original['protocol_sha256'] != evidence['protocol_sha256'] or
            archived_protocol != original['settings']):
        raise ValueError('archived protocol, production and inference definitions differ')
    if original != repeated:
        raise ValueError('complete observation reanalysis differs')
    for name, entry in original['cases'].items():
        if hashlib.sha256(gzip.decompress((out/entry['path']).read_bytes())).hexdigest() != entry['decompressed_sha256']:
            raise ValueError('detailed case inference differs: '+name)
    controls = json.loads((out/'momentum/results.json').read_text())
    if controls['failed'] or controls['planned'] != 12 or len(controls['cases']) != 12:
        raise ValueError('all twelve matched momentum controls are required')
    identifiers = {(r['particles'], r['target_K'], r['ensemble']) for r in controls['cases']}
    if identifiers != {(n, t, ensemble) for n in (108, 256, 864) for t in (300, 600) for ensemble in ('NPT', 'NVT')}:
        raise ValueError('momentum controls do not span every planned condition')
    for row in controls['cases']:
        folder = out/'momentum'/f"N{row['particles']}-T{row['target_K']}-{row['ensemble']}"
        if json.loads((folder/'comparison.json').read_text()) != row:
            raise ValueError('momentum control aggregate differs')
        if not row['passed'] or not row['exact_checkpoint'] or max(row['errors'].values()) > row['maximum_absolute_error']:
            raise ValueError('momentum implementation control failed')
        if max(row['maximum_absolute_total_momentum'], row['maximum_source_momentum']) > row['momentum_tolerance_eV_ps_per_A']:
            raise ValueError('momentum invariant failed')
        for name in ('checkpoint.npz', 'lammps/in.run', 'lammps/system.data', 'lammps/screen.txt'):
            if original_digest(folder/name) != row['source_sha256'][name]:
                raise ValueError('momentum control original changed: '+name)
    regression = json.loads((out/'default-temperature-regression.json').read_text())
    if not regression['passed'] or max(regression['errors']) > 1e-8:
        raise ValueError('default temperature-count regression failed')
    for kind, count in (('timestep', 6), ('timing', 9), ('backend', 6)):
        verify_controls(out/'controls'/kind, count)
    from matterweave_gui.trajectory import Trajectory
    from matterweave_gui.media import render_frame
    from matterweave.checkpoint import restart
    from PIL import Image
    import imageio_ffmpeg
    movies = {}
    for path in sorted(out.glob('*.mp4')):
        receipt = json.loads(path.with_suffix('.mp4.json').read_text()); source = out/receipt['source']; trajectory = Trajectory(source)
        expected_steps = [trajectory.steps[i] for i in receipt['frame_indices']]
        if receipt['trajectory_sha256'] != digest(source) or receipt['steps'] != expected_steps or receipt['interpolation'] or receipt['time_unit'] != 'ps':
            raise ValueError('movie differs from recorded coordinates or physical time')
        if receipt['frame_indices'] != list(range(len(trajectory.steps))):
            raise ValueError('confirmation movies require every recorded coordinate frame')
        reader = imageio_ffmpeg.read_frames(str(path)); next(reader); count = sum(1 for _ in reader)
        if count != len(expected_steps):
            raise ValueError('decoded movie count differs')
        with Image.open(path.with_suffix('.png')) as poster:
            expected = render_frame(trajectory[-1], dt=receipt['dt'], title=receipt['title'], time_unit='ps')
            if not np.array_equal(np.asarray(poster), np.asarray(expected)):
                raise ValueError('poster differs from final coordinates')
        stream = restart(source.parent/'checkpoint.npz', steps=0)
        try:
            phase = next(stream)
        finally:
            stream.close()
        if phase.step != trajectory.steps[-1] or not np.array_equal(phase.positions, np.asarray(trajectory[-1].positions)):
            raise ValueError('recorded final frame differs from checkpoint')
        movies[path.name] = dict(decoded_frames=count, physical_duration_ps=expected_steps[-1]*receipt['dt'], display_duration_seconds=count/receipt['fps'])
    if len(movies) != 4:
        raise ValueError('four recorded confirmation movies are required')
    result = dict(passed=True, artifacts=len(evidence['artifacts']), exact_reanalysis=True, trajectories_per_engine=396,
                  independent_roots=48, independent_roots_per_condition=8, matched_momentum_controls=12,
                  timestep_pairs=6, isolated_throughput_pairs=9, scalar_numpy_pairs=6, movies=movies,
                  interpretation='Integrity, complete-cohort inference and implementation checks; not proof of equilibration, interval coverage or material accuracy.')
    if write:
        write_json(out/'verification.json', result)
    return result


def publish(data, out, controls, momentum, legacy):
    environment = json.loads((data/'environment.json').read_text())
    if environment['pilot'] or environment['protocol_sha256'] != digest(PROTOCOL):
        raise ValueError('only unchanged production protocol may be published')
    original = json.loads((data/'analysis.json').read_text())
    if analyze(data, write=False) != original:
        raise ValueError('original analysis differs from all observations')
    out.mkdir(parents=True, exist_ok=False)
    for name in ('environment.json', 'npt-collection.json', 'nvt-collection.json', 'analysis.json', 'summary.json'):
        shutil.copy2(data/name, out/name)
    shutil.copy2(PROTOCOL, out/'protocol.json')
    shutil.copytree(data/'case-analysis', out/'case-analysis')
    for case in roots(environment['settings'])+branches(environment['settings']):
        folder = data/'raw'/case['name']; verify_case(folder)
        for source in sorted(folder.rglob('*')):
            if source.is_file():
                copy_original(source, out/'raw'/case['name']/source.relative_to(folder))
    for kind, count in (('timestep', 6), ('timing', 9), ('backend', 6)):
        folder = controls/kind; verify_controls(folder, count)
        for source in sorted(folder.rglob('*')):
            if source.is_file():
                copy_original(source, out/'controls'/kind/source.relative_to(folder))
    for name in ('environment.json', 'results.json'):
        destination = out/'momentum'/name; destination.parent.mkdir(exist_ok=True); shutil.copy2(momentum/name, destination)
    for source in momentum.glob('*/comparison.json'):
        destination = out/'momentum'/source.relative_to(momentum); destination.parent.mkdir(exist_ok=True)
        shutil.copy2(source, destination)
        for name in ('checkpoint.npz', 'lammps/in.run', 'lammps/system.data', 'lammps/screen.txt'):
            original_path = source.parent/name
            if original_path.exists():
                copy_original(original_path, destination.parent/name)
    shutil.copy2(legacy, out/'default-temperature-regression.json')
    from matterweave_gui.media import export_movie, render_frame
    from matterweave_gui.trajectory import Trajectory
    import PIL
    import imageio_ffmpeg
    write_json(out/'media-environment.json', dict(pillow=PIL.__version__, imageio_ffmpeg=imageio_ffmpeg.__version__,
        ffmpeg_version=imageio_ffmpeg.get_ffmpeg_version(), ffmpeg_sha256=digest(imageio_ffmpeg.get_ffmpeg_exe())))
    settings = environment['settings']
    for name in settings['recordings']['cases']:
        folder = out/'raw'/name; source = folder/'trajectory.dump.gz'; metadata = json.loads((folder/'run.json').read_text())
        movie = out/(name+'.mp4'); title = movie_title(metadata)
        receipt = export_movie(source, movie, dt=settings['dt_ps'], fps=settings['recordings']['fps'], title=title, time_unit='ps')
        receipt['source'] = str(source.relative_to(out)); write_json(movie.with_suffix('.mp4.json'), receipt)
        render_frame(Trajectory(source)[-1], dt=settings['dt_ps'], title=title, time_unit='ps').save(movie.with_suffix('.png'))
    artifacts = {str(path.relative_to(out)): digest(path) for path in sorted(out.rglob('*')) if path.is_file()}
    write_json(out/'evidence.json', dict(artifacts=artifacts, publisher_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL),
        analysis_sha256=digest(ROOT/'benchmarks/copper_confirmation_analysis.py'),
        media_sha256={name: digest(ROOT.parent/'matterweave-gui/matterweave_gui'/name) for name in ('media.py', 'trajectory.py')},
        storage='Original initial JSON, system.data and console screens are losslessly gzipped. Original receipt hashes apply to decompressed bytes. Detailed case analyses are separately gzipped. Verbose deterministic-control dumps remain local, with original hashes retained.'))
    return verify(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('kind', choices=('publish', 'verify'))
    for name in ('out', 'data', 'controls', 'momentum', 'legacy'):
        parser.add_argument('--'+name, type=Path, required=name == 'out')
    args = parser.parse_args()
    result = verify(args.out.resolve()) if args.kind == 'verify' else publish(args.data.resolve(), args.out.resolve(), args.controls.resolve(), args.momentum.resolve(), args.legacy.resolve())
    print(json.dumps(result, indent=2))

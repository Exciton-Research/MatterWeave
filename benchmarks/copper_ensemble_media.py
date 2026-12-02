#!/usr/bin/env python3
"""Render and verify four fresh NPT coordinate movies without interpolation."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks import copper_ensemble as experiment
from benchmarks.copper_confirmation_analysis import verify_case
from benchmarks.research_followup import digest, write_json


def verify(data):
    from matterweave_gui import media as renderer, trajectory as coordinate_reader
    from matterweave_gui.trajectory import Trajectory
    from matterweave_gui.media import render_frame
    from matterweave.checkpoint import restart
    from PIL import Image
    import imageio_ffmpeg
    media = data/'media'; manifest = json.loads((media/'manifest.json').read_text())
    for name, expected in manifest['artifacts'].items():
        if digest(media/name) != expected:
            raise ValueError('Movie artifact differs: '+name)
    current_helpers = {Path(module.__file__).name:Path(module.__file__) for module in (renderer, coordinate_reader)}
    if {Path(name).name for name in manifest['helpers_sha256']} != set(current_helpers) or len(manifest['helpers_sha256']) != 2:
        raise ValueError('Both recorded coordinate helpers are required')
    for name, expected in manifest['helpers_sha256'].items():
        # Original absolute paths identify the actual rendering environment;
        # verification resolves the installed helpers in the current checkout.
        if digest(current_helpers[Path(name).name]) != expected:
            raise ValueError('Coordinate renderer differs from recorded helper')
    cases = [c for c in experiment.parents(json.loads(experiment.PROTOCOL.read_text())) if c['replica'] == 0]
    if len(cases) != 4 or len(manifest['movies']) != 4:
        raise ValueError('All four model/temperature movies are required')
    records = {}
    for case in cases:
        name = case['model']+'-T'+str(case['target']); movie = media/(name+'.mp4')
        receipt = json.loads(movie.with_suffix('.mp4.json').read_text()); source = data/receipt['source']
        if source != data/'raw'/case['name']/'trajectory.dump.gz':
            raise ValueError('Movie source selection differs')
        verify_case(source.parent); trajectory = Trajectory(source)
        if (receipt['trajectory_sha256'] != digest(source) or receipt['frame_indices'] != list(range(81)) or
                receipt['steps'] != list(range(0, 80001, 1000)) or trajectory.steps != receipt['steps'] or
                receipt['interpolation'] or receipt['dt'] != .002 or receipt['time_unit'] != 'ps'):
            raise ValueError('Movie does not retain all original coordinate steps')
        reader = imageio_ffmpeg.read_frames(str(movie)); next(reader); count = sum(1 for _ in reader)
        if count != 81:
            raise ValueError('Decoded frame count differs from recorded coordinates')
        with Image.open(movie.with_suffix('.png')) as poster:
            expected = render_frame(trajectory[-1], dt=.002, time_unit='ps', title=receipt['title'])
            if not np.array_equal(np.asarray(poster), np.asarray(expected)):
                raise ValueError('Poster does not reproduce the final coordinate frame')
        stream = restart(source.parent/'checkpoint.npz', steps=0)
        try:
            phase = next(stream)
        finally:
            stream.close()
        if phase.step != 80000 or not np.array_equal(phase.positions, np.asarray(trajectory[-1].positions)):
            raise ValueError('Final recorded frame differs from native checkpoint')
        records[name] = dict(source=receipt['source'], decoded_frames=count, physical_duration_ps=160.,
            display_duration_seconds=count/receipt['fps'], trajectory_sha256=digest(source),
            checkpoint_sha256=digest(source.parent/'checkpoint.npz'), final_frame_equals_checkpoint=True)
    if records != manifest['movies']:
        raise ValueError('Movie verification differs from its manifest')
    return records


def render(data):
    import PIL
    import imageio_ffmpeg
    from matterweave_gui import media as renderer, trajectory as reader
    media = data/'media'; media.mkdir(exist_ok=False)
    p = json.loads(experiment.PROTOCOL.read_text()); records = {}
    for case in experiment.parents(p):
        if case['replica'] != 0:
            continue
        source = data/'raw'/case['name']/'trajectory.dump.gz'; verify_case(source.parent)
        name = case['model']+'-T'+str(case['target']); movie = media/(name+'.mp4')
        title = f"Fresh copper | {case['model']} | N=864 | {case['target']} K | NPT parent 0"
        receipt = renderer.export_movie(source, movie, dt=.002, fps=24, max_frames=81, title=title, time_unit='ps')
        receipt['source'] = str(source.relative_to(data)); write_json(movie.with_suffix('.mp4.json'), receipt)
        renderer.render_frame(reader.Trajectory(source)[-1], dt=.002, title=title, time_unit='ps').save(movie.with_suffix('.png'))
        records[name] = dict(source=receipt['source'], decoded_frames=81, physical_duration_ps=160.,
            display_duration_seconds=81/24, trajectory_sha256=digest(source),
            checkpoint_sha256=digest(source.parent/'checkpoint.npz'), final_frame_equals_checkpoint=True)
        print('Rendered all 81 recorded frames:', name, flush=True)
    manifest = dict(movies=records, artifacts={p.name:digest(p) for p in sorted(media.iterdir()) if p.is_file()},
        helpers_sha256={str(Path(module.__file__).resolve()):digest(module.__file__) for module in (renderer, reader)},
        program_sha256=digest(__file__), environment=dict(pillow=PIL.__version__, imageio_ffmpeg=imageio_ffmpeg.__version__,
            ffmpeg_sha256=digest(imageio_ffmpeg.get_ffmpeg_exe())),
        scope='One fresh NPT parent per potential and temperature. Actual coordinate frames, physical-time labels, no interpolation. Movies illustrate trajectories, not ensemble uncertainty or equilibration.')
    write_json(media/'manifest.json', manifest); return verify(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--verify', action='store_true'); args = parser.parse_args()
    records = verify(args.data.resolve()) if args.verify else render(args.data.resolve())
    print('Verified', len(records), 'fresh coordinate movies.')

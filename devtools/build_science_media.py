#!/usr/bin/env python3
"""Build documentation previews from verified recorded copper coordinates."""

import argparse
import hashlib
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'benchmarks/results/copper-ensemble'
NAMES = ('u3-T300', 'u3-T600', 'mishin-T300', 'mishin-T600')
PREVIEWS = ('mishin-T300', 'mishin-T600')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs():
    import PIL
    from matterweave_gui import media, trajectory

    original = json.loads((SOURCE/'media/manifest.json').read_text())
    helpers = {Path(m.__file__).name: digest(m.__file__) for m in (media, trajectory)}
    if any(helpers[Path(name).name] != expected for name, expected in original['helpers_sha256'].items()):
        raise ValueError('Use the recorded coordinate renderer and trajectory reader')
    paths = [SOURCE/'media/manifest.json']
    records = {}
    for name in NAMES:
        for suffix in ('.mp4', '.mp4.json', '.png'):
            path = SOURCE/'media'/(name+suffix)
            if digest(path) != original['artifacts'][path.name]:
                raise ValueError('Original media changed: '+str(path))
            paths.append(path)
        receipt = json.loads((SOURCE/'media'/(name+'.mp4.json')).read_text())
        if (receipt['steps'] != list(range(0, 80001, 1000)) or receipt['frame_indices'] != list(range(81))
                or receipt['dt'] != .002 or receipt['time_unit'] != 'ps' or receipt['interpolation']):
            raise ValueError('All recorded coordinate steps and physical-time labels required')
        source = SOURCE/receipt['source']
        if digest(source) != receipt['trajectory_sha256']:
            raise ValueError('Original recorded coordinates changed')
        records[name] = receipt
        if name in PREVIEWS:
            paths.append(source)
    return records, {str(p.relative_to(ROOT)): digest(p) for p in paths}, dict(
        pillow=PIL.__version__, renderer_sha256=helpers,
        program_sha256=digest(__file__))


def preview_frames(name, receipt):
    from PIL import Image
    from matterweave_gui.media import render_frame
    from matterweave_gui.trajectory import Trajectory

    trajectory = Trajectory(SOURCE/receipt['source'])
    if trajectory.steps != receipt['steps']:
        raise ValueError('Preview must retain the complete recorded step list')
    temperature = name.split('-T')[1]
    frames = []
    for frame in trajectory.iter_frames(range(81)):
        rgb = render_frame(frame, width=640, height=440, dt=.002, time_unit='ps',
            title='FCC copper | Mishin EAM1 | 864 atoms | '+temperature+' K | NPT parent 0')
        frames.append(rgb.quantize(colors=256, method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE))
    return frames


def retained(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError('Refuse to replace different documentation media: '+str(path))
    else:
        path.write_bytes(payload)


def verify(out):
    from PIL import Image

    manifest = json.loads((out/'manifest.json').read_text())
    records, source_hashes, environment = inputs()
    if manifest['source_sha256'] != source_hashes or manifest['environment'] != environment:
        raise ValueError('Documentation media inputs or rendering environment changed')
    for name, expected in manifest['artifacts'].items():
        if digest(out/name) != expected:
            raise ValueError('Documentation media changed: '+name)
    for name in NAMES:
        for suffix in ('.mp4', '.png'):
            if digest(out/(name+suffix)) != digest(SOURCE/'media'/(name+suffix)):
                raise ValueError('Full video and poster must retain the original bytes')
    decoded = {}
    for name in PREVIEWS:
        expected = preview_frames(name, records[name])
        with Image.open(out/(name+'.gif')) as gif:
            if gif.n_frames != 81 or gif.size != (640, 440) or gif.info.get('loop') != 0:
                raise ValueError('Preview dimensions, loop or complete frame count differ')
            for index, frame in enumerate(expected):
                gif.seek(index)
                if gif.info.get('duration') != 50 or gif.convert('RGB').tobytes() != frame.convert('RGB').tobytes():
                    raise ValueError('Decoded preview differs from recorded coordinates or timing')
        decoded[name] = dict(frames=81, duration_ms=4050, pixels_match_recorded_rendering=True)
    return dict(passed=True, manifest_sha256=digest(out/'manifest.json'),
        program_sha256=digest(__file__), videos=4, previews=decoded,
        scope='Recorded primary-cohort NPT parents, not the later 800-ps diagnostic study. '
              'GIF palette quantization only; every saved frame, no interpolation. '
              'Motion illustrates individual trajectories, not ensemble uncertainty or equilibration.')


def build(out):
    records, source_hashes, environment = inputs()
    out.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for name in NAMES:
        for suffix in ('.mp4', '.png'):
            target = out/(name+suffix)
            retained(target, (SOURCE/'media'/target.name).read_bytes())
            artifacts.append(target)
    for name in PREVIEWS:
        frames = preview_frames(name, records[name])
        buffer = io.BytesIO()
        frames[0].save(buffer, format='GIF', save_all=True, append_images=frames[1:],
            duration=50, loop=0, disposal=2, optimize=False)
        target = out/(name+'.gif'); retained(target, buffer.getvalue()); artifacts.append(target)
    manifest = dict(source_sha256=source_hashes, environment=environment,
        artifacts={p.name: digest(p) for p in artifacts},
        movies={name: dict(source=records[name]['source'], steps=records[name]['steps'],
            physical_window_ps=[0, 160], source_fps=records[name]['fps'],
            preview_fps=20 if name in PREVIEWS else None) for name in NAMES},
        scope='Public documentation copies of four verified videos and posters, plus two recorded-coordinate GIF previews.')
    retained(out/'manifest.json', (json.dumps(manifest, indent=2)+'\n').encode('ascii'))
    return verify(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'docs/media')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    result = verify(args.out.resolve()) if args.verify else build(args.out.resolve())
    print(json.dumps(result, indent=2))

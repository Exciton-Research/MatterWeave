#!/usr/bin/env python3
"""Render and verify the six additional-system movies from retained arrays."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(data):
    import numpy as np
    protocol = json.loads((data/'protocol.json').read_text())
    followup = json.loads((data/'polymer-relaxation/protocol.json').read_text())
    result = []
    for family in ('aluminium', 'polymer', 'water'):
        p = protocol[family]
        for temperature in p['temperatures']:
            name = f'{family}-s{p["sides"][-1]}-T{temperature:g}-r{protocol["seeds"][0]}'
            source = data/name/'configurations.npz'
            warm, end = p['warm'], p['end']
            if family == 'polymer':
                source = data/'polymer-relaxation'/name/'configurations.npz'
                warm, end = followup['warm'], followup['end']
            note = json.loads(source.with_name('summary.json').read_text())
            if digest(source) != note['artifacts']['configurations.npz']:
                raise ValueError('Recorded movie coordinates changed')
            with np.load(source, allow_pickle=False) as arrays:
                times = arrays['elapsed_ps']; steps = arrays['steps']
                mask = (times >= warm-1e-10) & (times <= end+1e-10)
                selected_steps = steps[mask].tolist(); selected_times = times[mask].tolist()
                particles = arrays['positions'].shape[1]
            labels = dict(aluminium='FCC aluminium', polymer='Eight-bead polymer melt', water='Rigid water with SPC/E parameters')
            units = 'reduced' if family == 'polymer' else 'K'
            detail = dict(aluminium='Mendelev 2008 EAM', polymer='Kremer-Grest WCA/FENE',
                          water='6 A shifted LJ + PPPM; O gold, H blue')[family]
            result.append(dict(name=f'{family}-T{temperature:g}'.replace('.', 'p'),
                source=str(source.relative_to(ROOT)), source_sha256=digest(source),
                steps=selected_steps, elapsed_ps=selected_times, time_unit=p['time_unit'],
                fps=20, particles=particles, title=f'{labels[family]} | {temperature:g} {units}',
                details=f'{detail} | {particles} particles | MatterWeave NVT | seed 202612061',
                cohort=f"Recorded {warm:g}-{end:g} {p['time_unit']} | Final endpoint included | No interpolation"))
    return result


def finish(out, items):
    import imageio_ffmpeg
    import numpy as np
    from PIL import Image
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    checks = []
    for item in items:
        name = item['name']; movie = out/(name+'.mp4')
        note = json.loads((out/(name+'.json')).read_text())
        for key in ('steps', 'elapsed_ps', 'time_unit', 'source_sha256'):
            if note[key] != item[key]:
                raise ValueError('Movie selection or unit changed')
        count, seconds = imageio_ffmpeg.count_frames_and_secs(str(movie))
        if count != len(item['steps']) or note['interpolation']:
            raise ValueError('Encoded movie has a different frame selection')
        sampled = {}
        decoder = imageio_ffmpeg.read_frames(str(movie), pix_fmt='rgb24'); next(decoder)
        try:
            for index, pixels in enumerate(decoder):
                if index in {0, count//2, count-1}:
                    reference = np.array(Image.open(out/f'{name}-{index}.png').convert('RGB'), dtype=np.int16)
                    decoded = np.frombuffer(pixels, dtype=np.uint8).reshape(reference.shape).astype(np.int16)
                    error = float(abs(reference-decoded).mean())
                    if error > 4:
                        raise ValueError('Decoded movie differs excessively from its browser image')
                    sampled[str(index)] = error
        finally:
            decoder.close()
        gif = out/(name+'.gif')
        subprocess.run([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-n', '-i', str(movie),
            '-filter_complex', 'fps=20,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',
            '-frames:v', '81', '-loop', '0', str(gif)], check=True)
        with Image.open(gif) as preview:
            if preview.n_frames != 81:
                raise ValueError('Preview has a different number of frames')
            for index in range(preview.n_frames):
                preview.seek(index)
                if preview.info.get('duration') != 50:
                    raise ValueError('Preview display cadence differs')
        checks.append(dict(name=name, frames=count, seconds=seconds, time_unit=item['time_unit'],
            decoded_sample_RGB_mean_absolute_error=sampled, source_sha256=item['source_sha256']))
        print('Verified', name, count, item['time_unit'], flush=True)
    record = dict(passed=True, schema='matterweave-system-movies-v1', movies=checks,
        artifacts={f.name:digest(f) for f in sorted(out.iterdir()) if f.suffix in ('.mp4', '.gif', '.png', '.json')},
        scope='Actual recorded particle centers, wrapped periodic cell, fixed camera, arbitrary display radii. Primary window and its final endpoint. No interpolation. Movies do not establish equilibration. Polymer uses reduced time, explicitly shown as tau.')
    (out/'verification.json').write_text(json.dumps(record, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'benchmarks/results/system-expansion')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--finish', action='store_true')
    args = parser.parse_args()
    items = plan(args.data.resolve()); out = args.out.resolve()
    if args.finish:
        finish(out, items); return
    import imageio_ffmpeg
    path = ROOT/'build/system-expansion/movie-plan.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=2)+'\n')
    gui = ROOT.parent/'matterweave-gui'
    env = dict(os.environ, FFMPEG_BINARY=imageio_ffmpeg.get_ffmpeg_exe())
    subprocess.run([sys.executable, str(gui/'experiments/render_webgl_movies.py'),
        '--workspace', str(ROOT), '--plan', str(path), '--out', str(out)], env=env, check=True)
    finish(out, items)


if __name__ == '__main__':
    main()

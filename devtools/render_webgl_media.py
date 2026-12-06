#!/usr/bin/env python3
"""Render documentation copper movies with the current browser WebGL scene.

Original media and scientific records are read-only inputs. This optional
workflow needs the sibling GUI checkout, its frontend development dependencies,
Playwright/Chromium, and the GUI media/array extras.
"""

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


def plan():
    main = ROOT/'benchmarks/results/copper-precision'
    warm = ROOT/'benchmarks/results/copper-native-precision'
    old = ROOT/'docs/media/precision'
    manifest = json.loads((old/'manifest.json').read_text())
    result = []
    for row in sorted(manifest['sources'], key=lambda r: r['name'] != 'main-C'):
        source = (main if row['archive'] == 'main' else warm)/row['source']
        note = json.loads((old/(row['name']+'.json')).read_text())
        if digest(source) != note['coordinates_sha256']:
            raise ValueError('Original precision coordinates changed')
        case = row['case']; engine = 'MatterWeave' if case.get('engine') == 'native' else 'LAMMPS'
        result.append(dict(name=row['name'], source=str(source.relative_to(ROOT)), source_sha256=digest(source),
            steps=note['steps'], elapsed_ps=note['elapsed_ps'], fps=note['fps'], particles=case['particles'],
            title=f"Copper at {case['target']} K", details=f"Mishin EAM1 | {case['particles']} atoms | {engine} NVT | parent 0",
            cohort='Precision study | registered primary window', origin_receipt=str((old/(row['name']+'.json')).relative_to(ROOT)),
            origin_receipt_sha256=digest(old/(row['name']+'.json'))))
    ensemble = ROOT/'benchmarks/results/copper-ensemble'
    for name in ('mishin-T300','mishin-T600','u3-T300','u3-T600'):
        path = ensemble/'media'/(name+'.mp4.json'); note = json.loads(path.read_text()); source = ensemble/note['source']
        if digest(source) != note['trajectory_sha256']:
            raise ValueError('Original NPT coordinates changed')
        model, temperature = name.split('-T')
        result.append(dict(name=name,source=str(source.relative_to(ROOT)),source_sha256=digest(source),
            steps=note['steps'],elapsed_ps=[s*note['dt'] for s in note['steps']],fps=20,particles=864,
            title=f'Copper at {temperature} K',details=f"{'Mishin EAM1' if model == 'mishin' else 'Universal-3'} | 864 atoms | MatterWeave NPT | parent 0",
            cohort='Common-window study | recorded NPT preparation',origin_receipt=str(path.relative_to(ROOT)),origin_receipt_sha256=digest(path)))
    return result


def finish(out):
    import imageio_ffmpeg
    import numpy as np
    from PIL import Image
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe(); results = []
    for item in plan():
        name = item['name']; record = json.loads((out/(name+'.json')).read_text())
        if record['steps'] != item['steps'] or record['elapsed_ps'] != item['elapsed_ps'] or record['interpolation']:
            raise ValueError('Recorded frame selection differs')
        movie = out/(name+'.mp4'); frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(movie))
        if frames != len(item['steps']): raise ValueError('Encoded frame count differs')
        checks = {}; indices = {0,frames//2,frames-1}
        decoder = imageio_ffmpeg.read_frames(str(movie), pix_fmt='rgb24'); next(decoder)
        try:
            for index, pixels in enumerate(decoder):
                if index in indices:
                    reference = np.asarray(Image.open(out/f'{name}-{index}.png').convert('RGB'), dtype=np.int16)
                    decoded = np.frombuffer(pixels,dtype=np.uint8).reshape(reference.shape).astype(np.int16)
                    error = float(np.abs(reference-decoded).mean())
                    if error > 4.: raise ValueError('Video differs excessively from its actual browser render')
                    checks[str(index)] = error
        finally: decoder.close()
        preview = out/(name+'.gif')
        subprocess.run([ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-n','-i',str(movie),'-filter_complex',
            'fps=20,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',
            '-frames:v','81','-loop','0',str(preview)], check=True)
        with Image.open(preview) as gif:
            if gif.n_frames != 81: raise ValueError('Preview must retain the first 81 recorded frames')
            for i in range(gif.n_frames):
                gif.seek(i)
                if gif.info.get('duration') != 50: raise ValueError('Preview frame timing differs')
        results.append(dict(name=name,decoded_frames=frames,display_seconds=seconds,preview_frames=81,
            sampled_browser_frame_RGB_mean_absolute_errors=checks,source_steps_exact=True,source_times_exact=True,
            source_sha256=item['source_sha256'],source_coordinate_file=item['source']))
        print('Verified',name,frames,'frames',flush=True)
    artifacts = {p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix in ('.mp4','.gif') or p.name in {row['name']+s for row in plan() for s in ('.png','.json')}}
    record = dict(schema='matterweave-webgl-media-verification-v1',passed=True,movies=results,artifacts=artifacts,
        scope='Original recorded scientific coordinates, steps and physical times. Current unchanged browser WebGL shader. '
              'Every source frame retained, no interpolation or new simulation. Fixed camera and arbitrary display radii. '
              'Videos illustrate trajectories, not equilibration or ensemble uncertainty.')
    (out/'verification.json').write_text(json.dumps(record,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--finish',action='store_true')
    args = parser.parse_args(); out = args.out.resolve()
    if not out.is_relative_to(ROOT): parser.error('Output must stay inside the engine checkout')
    if args.finish:
        finish(out); return
    gui = ROOT.parent/'matterweave-gui'; task = ROOT/'build/webgl-movies'; task.mkdir(parents=True,exist_ok=True)
    path = task/'plan.json'; path.write_text(json.dumps(plan(),indent=2)+'\n')
    import imageio_ffmpeg
    env = dict(os.environ,FFMPEG_BINARY=imageio_ffmpeg.get_ffmpeg_exe())
    subprocess.run([sys.executable,str(gui/'experiments/render_webgl_movies.py'),'--workspace',str(ROOT),'--plan',str(path),'--out',str(out)],env=env,check=True)
    finish(out)


if __name__ == '__main__':
    main()

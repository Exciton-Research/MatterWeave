#!/usr/bin/env python3
"""Render five fresh-material movies from verified native coordinates."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from benchmarks.analyze_materials_campaign import selected_movie
from benchmarks.materials_campaign import PROTOCOL, FAMILIES
from benchmarks.system_studies import ROOT, digest
from devtools.system_study_media import finish


def plan(data):
    protocol = json.loads(PROTOCOL.read_text()); movies = []
    for family in FAMILIES:
        candidates = [p for p in data.glob(family+'-s*/summary.json')
                      if selected_movie(json.loads(p.read_text()))]
        if len(candidates) != 1:
            raise ValueError('Expected one selected trajectory for '+family)
        note = json.loads(candidates[0].read_text()); folder = candidates[0].parent
        name = 'configurations.dump.gz' if note['ensemble'] == 'NPT' else 'configurations.npz'
        source = folder/name
        if digest(source) != note['artifacts'][name]:
            raise ValueError('Movie coordinate source changed')
        p = protocol[family]
        if name.endswith('.npz'):
            with np.load(source, allow_pickle=False) as arrays:
                steps = arrays['steps']; times = arrays['elapsed_ps']
        else:
            from matterweave_gui.trajectory import Trajectory
            reader = Trajectory(source); steps = np.array(reader.steps)
            times = steps*note['dt']
        keep = (times >= p['warm']-1e-10) & (times <= p['end']+1e-10)
        selected_times = times[keep]
        titles = dict(argon='Argon-scaled LFS fluid', silicon='Diamond silicon',
            salt='Molten sodium chloride', water='Refined rigid water', polymer='Fresh eight-bead polymer melt')
        detail = dict(argon='LFS 2.5 sigma | rho*=0.8', silicon='Stillinger-Weber | zero pressure',
            salt='Tosi-Fumi + PPPM | 1 bar | Na gold, Cl blue',
            water='SPC/E parameters | 7.5 A cutoff | O gold, H blue',
            polymer='Kremer-Grest | rho*=0.85 | fresh chain preparation')[family]
        # Keep metadata text clear of the particle scene at publication size.
        movies.append(dict(name=family, source=str(source.relative_to(ROOT)), source_sha256=digest(source),
            steps=steps[keep].tolist(), elapsed_ps=times[keep].tolist(), time_unit=note['time_unit'],
            fps=20, particles=note['particles'], seed=note['seed'], ensemble=note['ensemble'],
            title=f'{titles[family]} | target {note["target"]:g} '+('reduced' if family == 'polymer' else 'K'),
            details=detail,
            cohort=f'{note["particles"]} particles | {note["ensemble"]} | '+
                   f'Recorded {selected_times[0]:g}-{selected_times[-1]:g} {note["time_unit"]} | Final endpoint included'))
    return movies


def guide(out, items):
    text = """# Recorded fresh-material trajectories

These five movies use the current browser workbench's shaded WebGL renderer
and actual saved particle centers. All use seed 202612071. They are selected
illustrations from the complete 92-trajectory campaign, not extra independent
replicas. The [scientific results](../../materials-campaign-results.md) and
[fixed methods](../../materials-campaign.md) retain all states, measured
temperatures, practical comparisons and finite-window limitations.

Temperature labels denote thermostat targets. Argon uses the scaled
linear-force-shifted LJ model; silicon uses SW at zero pressure; molten NaCl
uses the recorded Tosi-Fumi law with PPPM at 1 bar. The refined water movie
uses the 7.5 A cutoff, alpha 0.6/A, order five and 40^3 mesh. The polymer
movie uses a fresh eight-bead WCA/FENE melt at reduced density 0.85.
Water colors are O gold/H blue; salt colors are Na gold/Cl blue. Display
radii and colors are arbitrary. Polymer bonds are not drawn.

Every full MP4 includes all selected saved frames and the final endpoint,
at 20 display frames/s without interpolation. Each GIF shows its first 81
frames at that same cadence. Statistical primary windows exclude the final
endpoint. Display duration is separate from simulation time. Silicon and
salt retain their changing recorded cells; coordinates wrap periodically.
Polymer time is explicitly reduced tau. Movies alone do not establish
equilibration, phase boundaries, transport or experimental accuracy.

"""
    for item in items:
        name = item['name']; times = item['elapsed_ps']; unit = item['time_unit']
        text += f"## {item['title']}\n\n[![Recorded {name} trajectory]({name}.gif)]({name}.mp4)\n\n"
        text += f"{item['particles']} particles, {item['ensemble']}. Full movie: {len(times)} frames, "
        text += f"{times[0]:g}-{times[-1]:g} {unit}. GIF: {times[0]:g}-{times[80]:g} {unit}.\n\n"
    text += """## Reproduce and verify

The [plan](plan.json), individual movie receipts and
[verification](verification.json) identify the source SHA256, every step
and elapsed time, the explicit unit, renderer hash and encoded video hash.
Verification decodes each full MP4 and checks its frame count, compares
first/middle/last frames with actual browser PNGs, and checks every GIF
frame's timing. Recorded positions are the source of both previews and MP4s.

Install the sibling GUI's optional media dependencies and frontend tools,
plus Playwright/Chromium, and run from the engine checkout into a new folder:

```bash
python devtools/materials_campaign_media.py --out build/fresh-material-movies
```

The optional publication wrapper reuses the unchanged runtime renderer and
adds model, sampling-window and physical/reduced-time labels. It changes no
simulation coordinates or particle types.
"""
    (out/'README.md').write_text(text)


def finalize(out, items):
    finish(out, items)
    guide(out, items)
    receipt = json.loads((out/'verification.json').read_text())
    for item in items:
        note = json.loads((out/(item['name']+'.json')).read_text())
        if note['compiled_scene_sha256'] != digest(out/'scene.mjs'):
            raise ValueError('Retained browser renderer differs from its receipt')
    receipt['artifacts'].update({name:digest(out/name) for name in ('scene.mjs', 'README.md')})
    receipt['programs'] = {str(p.relative_to(ROOT)):digest(p) for p in
        (Path(__file__).resolve(), ROOT/'devtools/system_study_media.py')}
    (out/'verification.json').write_text(json.dumps(receipt, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'benchmarks/results/materials-campaign')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--finish', action='store_true')
    args = parser.parse_args(); items = plan(args.data.resolve()); out = args.out.resolve()
    if args.finish:
        finalize(out, items); return
    import imageio_ffmpeg
    path = ROOT/'build/materials-campaign/movie-plan.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=2)+'\n')
    env = dict(os.environ, FFMPEG_BINARY=imageio_ffmpeg.get_ffmpeg_exe())
    subprocess.run([sys.executable, str(ROOT.parent/'matterweave-gui/experiments/render_webgl_movies.py'),
        '--workspace', str(ROOT), '--plan', str(path), '--out', str(out)], env=env, check=True)
    finalize(out, items)


if __name__ == '__main__':
    main()

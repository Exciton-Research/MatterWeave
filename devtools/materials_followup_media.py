#!/usr/bin/env python3
"""Render fixed selections from the completed precision and salt follow-up."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from benchmarks.materials_followup import PRECISION,SALT
from benchmarks.publish_materials_followup import SELECTED
from benchmarks.system_studies import ROOT,digest
from devtools.system_study_media import finish


def plan(data):
    result=[]
    for case in SELECTED:
        folder=data/'native'/case;note=json.loads((folder/'summary.json').read_text());family=note['family']
        p=json.loads((SALT if family=='salt' else PRECISION).read_text())[family]
        name='configurations.dump.gz' if note['ensemble']=='NPT' else 'configurations.npz'
        source=folder/name
        if digest(source)!=note['artifacts'][name]:raise ValueError('Recorded follow-up coordinates changed')
        if name.endswith('.npz'):
            with np.load(source,allow_pickle=False) as arrays:steps=arrays['steps'];times=arrays['elapsed_ps']
        else:
            from matterweave_gui.trajectory import Trajectory
            reader=Trajectory(source);steps=np.array(reader.steps);times=steps*note['dt']
        keep=(times>=p['warm']-1e-10)&(times<=p['end']+1e-10);selected=times[keep]
        titles=dict(argon='Argon-scaled LFS fluid',polymer='Eight-bead polymer melt',
                    silicon='Diamond silicon',salt='Refined molten sodium chloride')
        details=dict(argon='LFS 2.5 sigma | rho*=0.8 | fresh preparation',
            polymer='Kremer-Grest | rho*=0.85 | fresh preparation',
            silicon='Stillinger-Weber | zero pressure | fresh preparation',
            salt='Tosi-Fumi + PPPM 96^3 | 1 bar | Na gold, Cl blue')
        result.append(dict(name=family,source=str(source.relative_to(ROOT)),source_sha256=digest(source),
            steps=steps[keep].tolist(),elapsed_ps=selected.tolist(),time_unit=note['time_unit'],
            fps=20,particles=note['particles'],seed=note['seed'],ensemble=note['ensemble'],
            parent_age_offset_ps=8. if family=='salt' else 0.,
            title=f'{titles[family]} | target {note["target"]:g} '+('reduced' if family=='polymer' else 'K'),
            details=details[family],cohort=f'{note["particles"]} particles | '+
                ('Continuation ' if family=='salt' else 'Recorded ')+
                f'{selected[0]:g}-{selected[-1]:g} {note["time_unit"]} | Final endpoint included'))
    return result


def guide(out,items):
    text="""# Recorded precision and salt follow-up trajectories

These four illustrations use actual saved particle centers and the browser
workbench's current WebGL renderer. They come from the completed fixed
follow-up, separately from the preceding 92-trajectory campaign. The
[results](../../materials-followup-results.md) report all 96 native runs and
32 source controls from four separate seed groups. The [methods](../../materials-followup.md)
give every cohort, preparation and fixed comparison margin.

Argon, polymer and silicon use fresh seed 202612081. The refined salt uses
original seed 202612071 and preserves its original endpoint positions,
velocities and cell, with new thermostat/piston chains and no velocity
rescaling. Its displayed time is time after the refined restart, not total
parent age. Add 8 ps to obtain age since the original target-stage start.
The salt has a 96^3 mesh at alpha 0.6/A, order five; this is a thermal
continuation, distinct from the earlier short numerical-control branches.

Targets label thermostat settings; measured temperatures and pressures are
reported in the results. Every full MP4 shows all selected saved frames at
20 display frames/s without interpolation. GIFs retain the first 81 frames
at 50 ms/frame. The final endpoint appears in the movies and is excluded
from primary statistical means. Silicon and salt use their recorded changing
cells. Coordinates wrap periodically. Polymer time is reduced tau, and
polymer bonds are not drawn. Colors and display radii are arbitrary.
Movies do not establish equilibration, phase boundaries or experimental
accuracy.

"""
    for item in items:
        times=item['elapsed_ps'];unit=item['time_unit'];name=item['name']
        text+=f'## {item["title"]}\n\n[![Recorded {name} trajectory]({name}.gif)]({name}.mp4)\n\n'
        text+=f'{item["particles"]} particles, {item["ensemble"]}, seed {item["seed"]}. '
        text+=f'Full MP4: {len(times)} frames, {times[0]:g}-{times[-1]:g} {unit}. '
        text+=f'GIF: {times[0]:g}-{times[80]:g} {unit}.\n\n'
        if name=='salt':text+=f'Original parent ages: {times[0]+8:g}-{times[-1]+8:g} ps in the full MP4.\n\n'
    text+="""## Reproduce and verify

The [plan](plan.json), per-movie receipts and
[verification](verification.json) identify every recorded step and time,
the coordinate-source hash, retained renderer and encoded files. Each MP4
is decoded to check frame count and compare its first/middle/last frames
with browser PNGs. Every GIF frame's timing is checked.

Install the sibling GUI's media extras and frontend dependencies, plus
Playwright/Chromium, and run from the engine checkout into a new folder:

```bash
python devtools/materials_followup_media.py --out build/materials-followup-movies
```

The publication wrapper adds model, cohort and time labels to the unchanged
runtime renderer. It does not alter simulation coordinates.
"""
    (out/'README.md').write_text(text)


def finalize(out,items):
    finish(out,items);guide(out,items)
    receipt=json.loads((out/'verification.json').read_text())
    for item in items:
        note=json.loads((out/(item['name']+'.json')).read_text())
        if note['compiled_scene_sha256']!=digest(out/'scene.mjs'):raise ValueError('Retained renderer differs')
    receipt['artifacts'].update({name:digest(out/name) for name in ('scene.mjs','README.md')})
    receipt['programs']={str(p.relative_to(ROOT)):digest(p) for p in
        (Path(__file__).resolve(),ROOT/'devtools/system_study_media.py')}
    receipt['scope']+=' Salt time is measured after the refined restart; add 8 ps for original parent age.'
    (out/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'benchmarks/results/materials-followup')
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--finish',action='store_true')
    args=parser.parse_args();items=plan(args.data.resolve());out=args.out.resolve()
    if args.finish:finalize(out,items);return
    import imageio_ffmpeg
    path=ROOT/'build/materials-followup/movie-plan.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(items,indent=2)+'\n')
    env=dict(os.environ,FFMPEG_BINARY=imageio_ffmpeg.get_ffmpeg_exe())
    subprocess.run([sys.executable,str(ROOT.parent/'matterweave-gui/experiments/render_webgl_movies.py'),
        '--workspace',str(ROOT),'--plan',str(path),'--out',str(out)],env=env,check=True)
    finalize(out,items)


if __name__=='__main__':main()

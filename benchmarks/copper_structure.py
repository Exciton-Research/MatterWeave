#!/usr/bin/env python3
"""Descriptive first-shell coordination and reciprocal-cell FCC order."""
import argparse
import json
from pathlib import Path

import numpy as np


def measure(positions, cell, side, cutoff=3.1):
    """Observe one FCC supercell; cutoff is an analysis radius in angstrom."""
    if type(side) is not int or side < 2:
        raise ValueError('FCC structure checks require at least two conventional cells per side')
    x = np.asarray(positions, dtype=float)
    if x.shape != (4*side**3, 3) or not np.isfinite(x).all():
        raise ValueError('positions do not match the finite FCC supercell dimensions')
    if not all(cell.periodic) or not np.isfinite(cutoff) or not 0 < cutoff <= min(cell.face_heights)/2:
        raise ValueError('analysis radius must fit inside half every fully periodic cell face height')
    matrix = np.asarray(cell.vectors); reciprocal = np.linalg.inv(matrix)
    i, j = np.triu_indices(len(x), 1)
    fractional = (x[i]-x[j])@reciprocal
    if not np.isfinite(fractional).all():
        raise ValueError('coordinate differences exceed the finite structural range')
    fractional -= np.rint(fractional)
    displacement = fractional@matrix
    inside = np.einsum('ij,ij->i', displacement, displacement) < cutoff**2
    counts = np.bincount(np.concatenate((i[inside], j[inside])), minlength=len(x))
    # G200, G020, G002 follow the current reciprocal cell, including shear.
    reduced = (x@reciprocal) % 1.
    if not np.isfinite(reduced).all():
        raise ValueError('reciprocal coordinates exceed the finite structural range')
    phases = np.exp((4j*np.pi*side)*reduced)
    intensity = np.abs(phases.mean(axis=0))**2
    return dict(mean_coordination=float(counts.mean()), minimum_coordination=int(counts.min()),
                maximum_coordination=int(counts.max()), fraction_coordination_12=float(np.mean(counts == 12)),
                bragg_200=float(intensity[0]), bragg_020=float(intensity[1]), bragg_002=float(intensity[2]),
                mean_bragg_intensity=float(intensity.mean()))


def summarize(frames, side, dt, discard, end, cutoff=3.1):
    if not np.isfinite(dt) or dt <= 0 or not 0 <= discard < end:
        raise ValueError('structure summaries require a positive timestep and increasing time window')
    rows = [dict(step=frame.step, time_ps=frame.step*dt, **measure(frame.positions, frame.cell, side, cutoff)) for frame in frames]
    if not rows or any(b['step'] <= a['step'] for a, b in zip(rows, rows[1:])):
        raise ValueError('recorded structural steps must increase')
    selected = [r for r in rows if discard <= r['time_ps'] < end]
    if not selected:
        raise ValueError('no coordinate frames in the prescribed structural window')
    keys = [k for k in rows[0] if k not in ('step', 'time_ps')]
    return dict(analysis_radius_A=cutoff, discard_ps=discard, end_ps=end, frames=len(rows), selected_frames=len(selected),
                primary={key: dict(mean=float(np.mean([r[key] for r in selected])), minimum=min(r[key] for r in selected),
                                   maximum=max(r[key] for r in selected)) for key in keys}, series=rows,
                interpretation='Descriptive coordinate check on preselected native recordings; correlated frames, no replica interval or complete defect classification.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--side', type=int, default=6); parser.add_argument('--dt', type=float, default=.002)
    parser.add_argument('--discard', type=float, default=16.); parser.add_argument('--end', type=float, required=True)
    args = parser.parse_args()
    from matterweave_gui.trajectory import Trajectory
    from benchmarks.research_followup import digest
    source = Trajectory(args.trajectory)
    result = summarize(source.iter_frames(), args.side, args.dt, args.discard, args.end)
    result.update(source_sha256=digest(args.trajectory), program_sha256=digest(__file__))
    args.out.write_text(json.dumps(result, indent=2)+'\n', encoding='ascii')
    print(json.dumps(result['primary'], indent=2))

#!/usr/bin/env python3
"""Exact longer continuations of the original short-chain polymer cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from matterweave.checkpoint import restart, save_checkpoint
from benchmarks.analyze_system_studies import interval
from benchmarks.system_studies import ROOT, case_name, digest, polymer_observations, write_json

PROTOCOL = ROOT/'benchmarks/polymer-relaxation-protocol.json'


def collect(job):
    source, out, side, target, seed = job
    protocol = json.loads(PROTOCOL.read_text())
    name = case_name('polymer', side, target, seed)
    folder = Path(out)/name
    checkpoint = Path(source)/name/'final-checkpoint.npz'
    if (folder/'summary.json').exists():
        note = json.loads((folder/'summary.json').read_text())
        if note['source_sha256'] != digest(checkpoint) or note['protocol_sha256'] != digest(PROTOCOL):
            raise ValueError('Continuation protocol or parent changed')
        for filename, sha in note['artifacts'].items():
            if digest(folder/filename) != sha:
                raise ValueError('Continuation artifact changed')
        return dict(case=name, reused=True)
    folder.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    write_json(folder/'started.json', dict(protocol_sha256=digest(PROTOCOL),
        program_sha256=digest(__file__), source_sha256=digest(checkpoint)))
    frames = restart(checkpoint, steps=round((protocol['end']-protocol['source_time'])/protocol['dt']), pressure=True)
    rows, positions, steps = [], [], []
    with (folder/'scalars.csv').open('w') as stream:
        writer = None
        for frame in frames:
            if frame.step % protocol['configuration_stride_steps'] == 0:
                positions.append(frame.positions.copy()); steps.append(frame.step)
            if frame.step % protocol['scalar_stride_steps']:
                continue
            row = dict(step=frame.step, time=frame.step*protocol['dt'],
                temperature=2*frame.kinetic_energy/(3*len(frame.positions)-frame.removed_dof),
                potential_per_particle=frame.potential_energy/len(frame.positions),
                pressure=frame.pressure_tensor.scalar,
                **polymer_observations(frame.positions, frame.settings.box))
            if writer is None:
                if frame.step != round(protocol['source_time']/protocol['dt']):
                    raise ValueError('Continuation starts at the wrong source time')
                writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); rows.append(row)
    save_checkpoint(folder/'final-checkpoint.npz', frame)
    np.savez_compressed(folder/'configurations.npz', positions=np.array(positions), steps=np.array(steps),
        types=frame.types, lengths=frame.settings.box, elapsed_ps=np.array(steps)*protocol['dt'])
    primary = [r for r in rows if protocol['warm'] <= r['time'] < protocol['end']]
    middle = (protocol['warm']+protocol['end'])/2
    keys = [k for k in rows[0] if k not in ('step', 'time')]
    note = dict(case=name, side=side, target=target, seed=seed, particles=len(frame.positions),
        protocol_sha256=digest(PROTOCOL), program_sha256=digest(__file__), source_sha256=digest(checkpoint),
        source_time=protocol['source_time'], end_time=protocol['end'], sample_rows=len(primary),
        means={k:float(np.mean([r[k] for r in primary])) for k in keys},
        late_minus_early={k:float(np.mean([r[k] for r in primary if r['time'] >= middle])-
                                np.mean([r[k] for r in primary if r['time'] < middle])) for k in keys},
        elapsed_seconds=perf_counter()-started,
        artifacts={name:digest(folder/name) for name in ('scalars.csv', 'configurations.npz', 'final-checkpoint.npz')})
    write_json(folder/'summary.json', note)
    return dict(case=name, seconds=note['elapsed_seconds'], rg2=note['means']['rg2'])


def analyze(data, out):
    p = json.loads(PROTOCOL.read_text())
    parents = {}
    for side, target, seed in product(p['sides'], p['temperatures'], p['seeds']):
        folder = data/case_name('polymer', side, target, seed)
        note = json.loads((folder/'summary.json').read_text())
        if note['protocol_sha256'] != digest(PROTOCOL) or digest(folder/'scalars.csv') != note['artifacts']['scalars.csv']:
            raise ValueError('Continuation data changed')
        rows = np.genfromtxt(folder/'scalars.csv', delimiter=',', names=True)
        mask = (rows['time'] >= p['warm']) & (rows['time'] < p['end'])
        late = rows['time'] >= (p['warm']+p['end'])/2
        for key in note['means']:
            np.testing.assert_allclose([rows[key][mask].mean(), rows[key][mask & late].mean()-rows[key][mask & ~late].mean()],
                [note['means'][key], note['late_minus_early'][key]], rtol=2e-12, atol=1e-12)
        parents[(side, target, seed)] = note
    report = dict(protocol_sha256=digest(PROTOCOL), continued_parents=16, new_independent_parents=0, states=[], temperature_response=[], size_response=[])
    keys = tuple(next(iter(parents.values()))['means'])
    for side, target in product(p['sides'], p['temperatures']):
        group = [parents[(side, target, seed)] for seed in p['seeds']]
        report['states'].append(dict(side=side, target=target, particles=group[0]['particles'],
            observations={k:interval([r['means'][k] for r in group]) for k in keys},
            late_minus_early={k:interval([r['late_minus_early'][k] for r in group]) for k in keys}))
    for side in p['sides']:
        report['temperature_response'].append(dict(side=side, high_minus_low={k:interval([
            parents[(side, p['temperatures'][1], seed)]['means'][k]-parents[(side, p['temperatures'][0], seed)]['means'][k]
            for seed in p['seeds']]) for k in keys}))
    for target in p['temperatures']:
        values = {}
        for key in keys:
            a = np.array([parents[(p['sides'][0], target, seed)]['means'][key] for seed in p['seeds']])
            b = np.array([parents[(p['sides'][1], target, seed)]['means'][key] for seed in p['seeds']])
            average = float(b.mean()-a.mean()); se = float(np.sqrt(a.var(ddof=1)/4+b.var(ddof=1)/4))
            from benchmarks.system_studies import T95
            values[key] = dict(mean=average, low=average-T95*se, high=average+T95*se)
        report['size_response'].append(dict(target=target, large_minus_small=values))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'results.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--analyze', type=Path)
    args = parser.parse_args()
    if args.analyze:
        analyze(args.analyze, args.out); return
    if args.production is None:
        parser.error('Supply --production or --analyze')
    args.out.mkdir(parents=True, exist_ok=True)
    p = json.loads(PROTOCOL.read_text())
    jobs = [(str(args.production.resolve()), str(args.out.resolve()), side, target, seed)
            for side, target, seed in product(p['sides'], p['temperatures'], p['seeds'])]
    registration = dict(protocol_sha256=digest(PROTOCOL), program_sha256=digest(__file__),
        sources={case_name('polymer', side, target, seed):digest(args.production/case_name('polymer', side, target, seed)/'final-checkpoint.npz')
                 for side, target, seed in product(p['sides'], p['temperatures'], p['seeds'])})
    path = args.out/'registration.json'
    if path.exists():
        if json.loads(path.read_text()) != registration:
            raise ValueError('Continuation registration changed')
    else:
        write_json(path, registration)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(collect, job) for job in jobs]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    analyze(args.out, args.out)


if __name__ == '__main__':
    main()

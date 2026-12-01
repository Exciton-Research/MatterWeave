#!/usr/bin/env python3
"""Generate the calibrated NumPy benchmark tables from completed raw trials."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess

if __package__:
    from .provenance import verify_runtime
else:
    from provenance import verify_runtime

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'benchmarks/results/softcore-numpy-throughput'


def generate(historical=False):
    path=DIRECTORY/'results.json';report=json.loads(path.read_text());settings=report['settings']
    assert report.get('completed_utc') and not settings['smoke']
    assert settings['sides']==[4,6,8] and settings['large_sides']==[12,16]
    assert settings['activations']==[.25,.7,1.] and settings['repeats']==7 and settings['seconds']>=.5
    assert report['idle_probe']['measured'] and report['idle_probe']['background_busy_percent']<=10
    validation=json.loads((ROOT/'benchmarks/results/softcore-numpy/validation.json').read_text())
    hashes=report['environment']['module_sha256'];verify_runtime(hashes,historical=historical,commit=validation['runtime_commit'])
    timing_validation=json.loads((DIRECTORY/'validation.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==timing_validation['results_sha256']
    program=(subprocess.check_output(['git','show',timing_validation['program_commit']+':benchmarks/softcore_throughput.py'],cwd=ROOT)
             if historical else (ROOT/'benchmarks/softcore_throughput.py').read_bytes())
    assert hashlib.sha256(program).hexdigest()==report['program_sha256']
    cases=report['cases'];assert len(cases)==60
    fractions=[]
    for case in cases:
        assert len(case['trials'])==7
        for trial in case['trials']:
            for name in trial['order']:
                value=trial[name];assert value['seconds']>=settings['seconds']
                fractions.append(value['process_cpu_seconds']/value['seconds'])
        for name,summary in case['summary'].items():
            if name=='paired_speedup':continue
            assert summary['rate']==median(trial[name]['rate'] for trial in case['trials'])
    env=report['environment'];probe=report['idle_probe']
    lines=['# Calibrated NumPy soft-core LJ measurements','',
           'The explicit NumPy and unchanged range-preserving reference models use',
           'the same initial states, parameters and short integration segments.',
           'Seven trials interleave implementations in a seeded random order.',
           'Each timed trial runs for at least 0.5 seconds; initialization is',
           'excluded and recorded separately. The three activations are 0.25, 0.7 and 1.','',
           'Hardware: `'+env['cpu_model']+'`; selected CPU '+str(probe['selected_cpu'])+
           ', sampled background utilization '+f"{probe['background_busy_percent']:.1f}%"+'.',
           'Python '+env['python']+', NumPy '+env['numpy']+'; BLAS and OpenMP each use one thread.',
           f'Process CPU/wall fractions across trials: median {median(fractions):.3f}, range [{min(fractions):.3f}, {max(fractions):.3f}].',
           'The idle probe samples one half-second before timing. Affinity, clock',
           'settings, load, CPU time and raw trials are retained; host-wide quiet',
           'and absence of frequency drift are not guaranteed.','',
           '## Matched integration with pressure','',
           '| N | Activation | Reference steps/s | NumPy steps/s [trial range] | Paired speedup | Ordinary array steps/s |',
           '|---|---|---|---|---|---|']
    tex=[r'\begin{tabular}{rrrrr}',r'\toprule',r'$N$ & $\lambda$ & Reference & NumPy & Ratio \\',r'\midrule']
    for case in cases:
        if case['operation']!='integration' or 'reference' not in case['summary']:continue
        summary=case['summary'];ref=summary['reference'];fast=summary['numpy'];ordinary=summary.get('ordinary_array')
        lines.append(f"| {case['particles']} | {case['activation']:.2f} | {ref['rate']:.2f} | {fast['rate']:.1f} [{fast['minimum']:.1f}, {fast['maximum']:.1f}] | {summary['paired_speedup']:.1f}x | "+(f"{ordinary['rate']:.1f}" if ordinary else '-')+' |')
        tex.append(f"{case['particles']} & {case['activation']:.2f} & {ref['rate']:.2f} & {fast['rate']:.1f} & {summary['paired_speedup']:.1f} " + r"\\")
    tex.extend((r'\bottomrule',r'\end{tabular}'))
    lines.extend(['','Rates are medians of seven trial rates. Ranges are extrema, not confidence',
                  'intervals. Speedup is the median paired ratio. The ordinary-array control',
                  'exists only at activation one, using the same LJ energy-shift convention.',
                  'The large gain against rational reference arithmetic does not imply a',
                  'gain against optimized ordinary LJ or LAMMPS.','',
                  '## Larger NumPy-only cases','',
                  '| N | Activation | Integration steps/s [trial range] | With JSON output |',
                  '|---|---|---|---|'])
    for case in cases:
        if case['operation']!='integration' or case['particles']<=512:continue
        fast=case['summary']['numpy'];output=next(c for c in cases if c['particles']==case['particles'] and c['activation']==case['activation'] and c['operation']=='output')['summary']['numpy']
        lines.append(f"| {case['particles']} | {case['activation']:.2f} | {fast['rate']:.1f} [{fast['minimum']:.1f}, {fast['maximum']:.1f}] | {output['rate']:.1f} |")
    lines.extend(['','Large-system validation independently sums reference radial forces for',
                  'three selected owners and all their neighbors; full reference timing is',
                  'not performed there. The smaller cases check full energy, forces and',
                  'virial before timing. Separate fixed-state force and force-plus-virial',
                  'rates, initialization and serialization-only costs are in the raw report.','',
                  '## Reproduce and interpret','',
                  'Finish other local validation runs first, then use the arrays extra:','',
                  '```sh','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \\\n  python3 -m benchmarks.softcore_throughput --out build/softcore-throughput','```','',
                  'The jittered lattice seed is 42, spacing 1.3, epsilon 0.2, sigma 1.1,',
                  'cutoff 2.5 with energy shift, and timestep 0.0002. Integration replays',
                  '12-step batches of identical initial conditions to meet the duration',
                  'target. These timings do not assess long-trajectory stability or speed.',
                  'Output encodes full frame JSON in memory; disk latency is excluded.',
                  'Pressure/output differences are noisy increments, not isolated kernel costs.','',
                  'The Linux idle probe binds to the least-busy allowed CPU and rejects a',
                  'sample above 10% background use. Other hosts require an explicit',
                  '`--allow-unmeasured-idle` limitation; such a run does not reproduce this',
                  'recorded idle measurement. `--smoke` is only an execution check.','',
                  'Raw measurements: [results.json](../benchmarks/results/softcore-numpy-throughput/results.json).',
                  'Regenerate with `python3 paper/generate_numpy_throughput.py`.',
                  'Use `--historical-snapshot` in a Git checkout after runtime changes.'])
    evidence=dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),runtime_commit=validation['runtime_commit'],runtime_modules=len(hashes),cases=len(cases),matched_cases=sum('reference' in c['summary'] for c in cases),trial_count=len(fractions),process_cpu_wall_fraction=dict(median=median(fractions),minimum=min(fractions),maximum=max(fractions)),limits='Single-host interleaved timings of fixed states and repeated short batches; no long-trajectory or LAMMPS throughput claim.')
    return {ROOT/'docs/softcore-benchmarks.md':'\n'.join(lines)+'\n',ROOT/'paper/generated/numpy-throughput.tex':'\n'.join(tex)+'\n',ROOT/'paper/numpy-throughput-evidence.json':json.dumps(evidence,indent=2)+'\n'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');parser.add_argument('--historical-snapshot',action='store_true');args=parser.parse_args()
    for path,content in generate(args.historical_snapshot).items():
        if args.check:assert path.read_text()==content,'stale generated output: '+str(path)
        else:path.write_text(content)
    print('Verified 60 calibrated cases and generated benchmark summaries')


if __name__=='__main__':main()

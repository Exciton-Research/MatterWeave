#!/usr/bin/env python3
"""Generate the longer benchmark summary without rerunning the measurements."""

import argparse
import json
from pathlib import Path

if __package__:
    from .provenance import verify_runtime
else:
    from provenance import verify_runtime


ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'benchmarks/results/reference-throughput'


def generate(historical=False):
    baseline=json.loads((DIRECTORY/'reference.json').read_text())
    current=json.loads((DIRECTORY/'results.json').read_text())
    assert baseline['settings']==current['settings']
    for field in ('cpu_model','affinity','python','numpy','threads'):
        assert baseline['environment'][field]==current['environment'][field],field
    assert len(baseline['cases'])==len(current['cases'])==6
    verify_runtime(current['environment']['module_sha256'],historical=historical)
    lines=['# Longer reference-kernel measurements','','These are single-host wall times for matched activation-one LJ and CHARMM',
           'limits, with 12 integration steps per trial and five repetitions. A warm-up',
           'precedes timing. The hardware is `'+current['environment']['cpu_model']+'`,',
           'CPU affinity `'+str(current['environment']['affinity'])+'`, Python '+current['environment']['python']+', NumPy '+current['environment']['numpy']+'.',
           'BLAS and OpenMP each use one thread. Both runs use the same seed, lattice,',
           'coefficients, cutoff conventions and timestep. The baseline already contains',
           'the original audit corrections; this comparison measures the subsequent',
           'neighbor-cutoff optimization.','',
           '## Integration throughput','',
           '| Family | N | Baseline, no pressure (steps/s) | Optimized, no pressure | Baseline, pressure | Optimized, pressure [trial range] | Pressure speedup | Ordinary array, pressure |',
           '|---|---|---|---|---|---|---|---|']
    table=[r'\begin{tabular}{llrrr}',r'\toprule',r'Family & $N$ & Baseline & Optimized & Ratio \\',r'\midrule']
    costs=[]
    for before,after in zip(baseline['cases'],current['cases']):
        assert (before['family'],before['particles'])==(after['family'],after['particles'])
        a=before['softcore']['medians'];b=after['softcore']['medians'];steps=current['settings']['steps']
        rates=[steps/trial['integration_pressure_seconds'] for trial in after['softcore']['trials']]
        ratio=a['integration_pressure_seconds']/b['integration_pressure_seconds']
        lines.append(f"| {after['family'].upper()} | {after['particles']} | {steps/a['integration_seconds']:.3f} | {steps/b['integration_seconds']:.3f} | {steps/a['integration_pressure_seconds']:.3f} | {steps/b['integration_pressure_seconds']:.3f} [{min(rates):.3f}, {max(rates):.3f}] | {ratio:.2f}x | {steps/after['ordinary']['medians']['integration_pressure_seconds']:.1f} |")
        if after['particles']>=216:
            table.append(f"{after['family'].upper()} & {after['particles']} & {steps/a['integration_pressure_seconds']:.3f} & {steps/b['integration_pressure_seconds']:.3f} & {ratio:.2f} \\\\")
        costs.append(f"| {after['family'].upper()} | {after['particles']} | {1000*b['reference_forces_seconds_per_call']:.3f} | {1000*b['reference_pressure_seconds_per_call']:.3f} | {1000*b['integration_pressure_initialization_seconds']:.3f} | {1000*b['integration_pressure_output_seconds']/steps:.3f} | {1000*b['serialization_only_seconds']/steps:.3f} |")
    table.extend((r'\bottomrule',r'\end{tabular}'))
    lines+=['','Rates use the median elapsed time. Brackets span the minimum and maximum',
            'observed trial rates; they are not confidence intervals. Ordinary array',
            'paths are separate controls and remain substantially faster.','',
            '## Separate optimized costs','',
            '| Family | N | Reference force call (ms) | Reference force + virial (ms) | Pressure initialization (ms) | Pressure + output per step (ms) | Serialization only per frame (ms) |',
            '|---|---|---|---|---|---|---|',*costs,'',
            'Reference calls evaluate a fixed state and rebuild neighbors; they are',
            'not isolated array-kernel timings. Initialization includes the initial',
            'force evaluation. Integration timings exclude initialization and include',
            'normal neighbor management. Output serializes full position, velocity,',
            'force, energy and pressure records to JSON in memory; it excludes disk',
            'latency. Serialization-only timing uses one already computed frame.',
            'Differences between pressure or output totals are noisy increments, not',
            'independently measured pressure/output kernel costs.','',
            'The programs validate matched trajectories before timing. All raw trial',
            'times, absolute errors and 308 runtime module hashes are retained in the',
            '[baseline](../benchmarks/results/reference-throughput/reference.json) and',
            '[optimized report](../benchmarks/results/reference-throughput/results.json).',
            'The [verification record](../benchmarks/results/reference-throughput/validation.json)',
            'includes exact continuations, test results and refreshed LAMMPS comparisons.','',
            'Runs used one CPU on one host, with the baseline run followed by the',
            'optimized run. Other local validation processes were active. Five trials',
            'and this ordering do not eliminate host load, thermal or clock drift.',
            'Nonunit activation, longer physical trajectories, image multiplicity and',
            'other force fields require separate measurements. These results do not',
            'establish a speed comparison with LAMMPS.','',
            'Reproduce with the arrays extra:','', '```sh',
            'PYTHONPATH=. python3 -m benchmarks.reference_throughput --out /tmp/mw-throughput','```','',
            'To time an installed baseline, run the same script by absolute path from',
            'outside the checkout with `PYTHONPATH` pointing to that installation and',
            'its NumPy dependency. Regenerate this summary with',
            '`python paper/generate_throughput.py --historical-snapshot`.']
    return {ROOT/'docs/reference-benchmarks.md':'\n'.join(lines)+'\n',ROOT/'paper/generated/recent-throughput-table.tex':'\n'.join(table)+'\n'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
    parser.add_argument('--historical-snapshot',action='store_true');args=parser.parse_args()
    for path,text in generate(args.historical_snapshot).items():
        if args.check:assert path.read_text()==text,'generated benchmark summary is stale: '+str(path)
        else:path.write_text(text,encoding='utf-8')
    print('Verified six matched benchmark cases and the selected runtime snapshot')


if __name__=='__main__':main()

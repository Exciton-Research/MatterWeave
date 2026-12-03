#!/usr/bin/env python3
"""Generate full-precision interval decisions for the reviewed copper cohort."""

import json
from math import isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.research_followup import digest, write_json

PAPER = ROOT/'paper'
DATA = ROOT/'benchmarks/results/copper-ensemble/analysis.json'


def decision(estimate):
    """Classify the recorded interval, never the rounded mean or endpoints."""
    lower, upper = estimate['lower'], estimate['upper']
    if not all(isfinite(v) for v in (lower, upper)) or lower > upper:
        raise ValueError('ordered finite interval required')
    return 'excludes zero' if lower > 0 or upper < 0 else 'includes zero'


def generate():
    report = json.loads(DATA.read_text()); macros = []; claims = {}
    for row in report['conditions']:
        meta = row['condition']; prefix = ('UThree' if meta['model'] == 'u3' else 'Mishin')+meta['corner']
        for label, estimate in (('EnergyMinusStrain', row['method_minus_strain']['energy']),
                ('EnergyHalfDifference', row['estimators']['energy']['0.0001']['half_difference'])):
            key = prefix+label
            claims[key] = dict(estimate=estimate, decision=decision(estimate))
            macros.append('\\newcommand{\\Review'+key+'Decision}{'+decision(estimate)+'}')
            for bound in ('mean', 'lower', 'upper'):
                value = round(estimate[bound], 3)
                macros.append('\\newcommand{\\Review'+key+bound.capitalize()+'}{'+f'{0. if value == 0 else value:.3f}'+'}')
    output = PAPER/'generated/copper-review-numbers.tex'
    output.write_text('\n'.join(macros)+'\n', encoding='ascii')
    evidence = dict(schema='matterweave-copper-review-claims-v1',
        original_analysis_sha256=digest(DATA), generator_sha256=digest(__file__), claims=claims,
        output_sha256={str(output.relative_to(PAPER)): digest(output)},
        scope='Original cohort, unchanged estimates. Full-precision intervals touching or spanning zero include zero. '
            'Pointwise parent intervals have uncalibrated coverage; these labels do not test equivalence.')
    write_json(PAPER/'copper-review-evidence.json', evidence)
    return evidence


if __name__ == '__main__':
    generate()

#!/usr/bin/env python3
"""Render the verified exploratory, gauge-invariant curvature decomposition."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); PAPER = ROOT/'paper'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from benchmarks.research_followup import digest, write_json

DATA = ROOT/'benchmarks/results/copper-mechanism'
LABELS = dict(nonlinear_density='Nonlinear density', remaining_regular='Remaining regular',
    cutoff_boundary='Cutoff boundary', fluctuation='Fluctuation')
MODELS = dict(u3='Universal-3', mishin='Mishin EAM1')


def number(value, digits=5):
    rounded = round(value, digits)
    return f'{0. if rounded == 0 else rounded:.{digits}f}'


def estimate(v):
    return number(v['mean'])+' ['+number(v['lower'])+', '+number(v['upper'])+']'


def generate():
    report = json.loads((DATA/'analysis.json').read_text()); verification = json.loads((DATA/'verification.json').read_text())
    if not verification['passed'] or not verification['complete_reanalysis'] or verification['analysis_sha256'] != digest(DATA/'analysis.json'):
        raise ValueError('complete mechanism reanalysis required')
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.7)); macros = []; tables = {}
    for column, row in enumerate(report['paths']):
        decomposition = row['decomposition']; model = row['model']; prefix = 'UThree' if model == 'u3' else 'Mishin'
        for line, (contrast, title) in enumerate((('total', 'C minus A'), ('mixed_difference', 'A - B + C - D'))):
            ax = axes[line, column]; values = decomposition['contrasts'][contrast]
            for i, key in enumerate(decomposition['component_order']):
                v = values['components'][key]
                ax.errorbar(i, v['mean'], yerr=[[v['mean']-v['lower']], [v['upper']-v['mean']]], fmt='o',
                    capsize=3, color=('#2478a5', '#b45c26', '#428054', '#77558b')[i])
                for bound in ('mean', 'lower', 'upper'):
                    name = prefix+('Change' if contrast == 'total' else 'Interaction')+''.join(x.capitalize() for x in key.split('_'))+bound.capitalize()
                    macros.append('\\newcommand{\\Mechanism'+name+'}{'+number(v[bound], 5 if key == 'nonlinear_density' else 3)+'}')
            ax.axhline(0., color='black', linewidth=.7); ax.grid(axis='y', alpha=.2)
            ax.set(title=MODELS[model]+' / '+title, ylabel='GPa', xticks=range(4))
            ax.set_xticklabels(['Density D', 'Remaining R', 'Boundary', 'Fluctuation'], rotation=15, fontsize=7)
            rows = [['Component', 'C minus A (GPa)', 'Interaction (GPa)']]
            for key in decomposition['component_order']:
                rows.append([LABELS[key], estimate(decomposition['contrasts']['total']['components'][key]),
                    estimate(decomposition['contrasts']['mixed_difference']['components'][key])])
            rows.append(['Total', estimate(decomposition['contrasts']['total']['total']),
                estimate(decomposition['contrasts']['mixed_difference']['total'])])
            tables[model] = rows
    fig.tight_layout()
    pdf = PAPER/'copper-mechanism-components.pdf'; png = PAPER/'copper-mechanism-components.png'
    fig.savefig(pdf, metadata={'CreationDate': None, 'ModDate': None}); fig.savefig(png, dpi=180); plt.close(fig)
    outputs = [pdf, png]
    numbers = PAPER/'generated/copper-mechanism-numbers.tex'; numbers.write_text('\n'.join(macros)+'\n', encoding='ascii'); outputs.append(numbers)
    for model, rows in tables.items():
        path = PAPER/'generated'/('copper-mechanism-'+model+'.tex')
        text = '\\begin{tabular}{lrr}\n\\toprule\n'+'\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n'
        path.write_text(text, encoding='ascii'); outputs.append(path)
    evidence = dict(input_sha256={name: digest(DATA/name) for name in ('analysis.json', 'evidence.json', 'verification.json')},
        generator_sha256=digest(__file__), output_sha256={str(path.relative_to(PAPER)): digest(path) for path in outputs},
        rendering=dict(numpy=np.__version__, matplotlib=matplotlib.__version__, font_family='DejaVu Sans'),
        scope=report['scope'])
    write_json(PAPER/'copper-mechanism-evidence.json', evidence); return evidence


if __name__ == '__main__':
    generate()

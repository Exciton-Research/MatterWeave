#!/usr/bin/env python3
"""Render all outcomes of the complete registered diagnostic sampling study."""

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); PAPER = ROOT/'paper'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.research_followup import digest, write_json
from paper.generate_copper_review import decision

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
DATA = ROOT/'benchmarks/results/copper-sampling'
PRODUCTION_VALIDATION = ROOT/'benchmarks/results/copper-sampling-validation/production.json'


def number(value, digits=3):
    rounded = round(value, digits)
    return f'{0. if rounded == 0 else rounded:.{digits}f}'


def estimate(v, digits=3):
    return number(v['mean'], digits)+' ['+number(v['lower'], digits)+', '+number(v['upper'], digits)+']'


def condition(key):
    engine, state, sampler, dt, n = key[:5]
    text = ('MW' if engine == 'native' else 'LMP')+' '+state+' '+('L' if sampler == 'langevin' else 'NH')
    text += f' {1000*dt:g}fs N{n}'
    if len(key) == 6:
        text += f' h={key[5]:g}'
    return text


def macro_key(key):
    engine, state, sampler, dt, n = key[:5]
    return ('Native' if engine == 'native' else 'Source')+state+('Langevin' if sampler == 'langevin' else 'NH')+('OneFs' if dt == .001 else 'TwoFs')+('Small' if n == 864 else 'Large')


def errorbar(ax, x, value, color, marker='o'):
    ax.errorbar(x, value['mean'], yerr=[[value['mean']-value['lower']], [value['upper']-value['mean']]],
        fmt=marker, color=color, capsize=3, markersize=4)


def generate():
    report = json.loads((DATA/'analysis.json').read_text()); verification = json.loads((DATA/'verification.json').read_text())
    if (not verification['passed'] or not verification['complete_reanalysis'] or
            verification['analysis_sha256'] != digest(DATA/'analysis.json') or report['configurations_checked'] != 5832):
        raise ValueError('complete registered archive and reanalysis required')
    production_path = PRODUCTION_VALIDATION
    production = json.loads(production_path.read_text())
    if (not production['passed'] or production['archive_verification_sha256'] != digest(DATA/'verification.json')
            or production['verifier_sha256'] != digest(ROOT/'benchmarks/verify_copper_sampling.py')):
        raise ValueError('registered gate provenance and terminal checkpoints must be verified')
    outputs = []; macros = []; fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.8))
    primary = [['Condition', 'Energy response (GPa)', 'Virial response (GPa)', 'Analytic response (GPa)']]
    moments = [['Condition', 'Temperature (K)', 'Kinetic variance ratio', 'Normal pressure (GPa)']]
    strain_table = [['Condition', 'Cauchy (GPa)', 'Second Piola (GPa)']]
    for column, state in enumerate(('A', 'C')):
        rows = [r for r in report['conditions'] if r['condition'][1] == state]
        labels = []
        for i, row in enumerate(rows):
            key = row['condition']
            labels.append(('MW' if key[0] == 'native' else 'LMP')+'\n'+
                ('L' if key[2] == 'langevin' else 'NH')+f' {1000*key[3]:g}fs\nN{key[4]}')
            errorbar(axes[0, column], i, row['estimators']['energy'], '#2478a5')
            primary.append([condition(key), *(estimate(row['estimators'][route]) for route in ('energy', 'virial', 'analytic'))])
            moments.append([condition(key), estimate(row['scalar']['temperature']),
                estimate(row['kinetic_variance_ratio']), estimate(row['scalar']['pyy'])])
            prefix = macro_key(key)
            for bound in ('mean', 'lower', 'upper'):
                macros.append('\\newcommand{\\Sampling'+prefix+'Energy'+bound.capitalize()+'}{'+number(row['estimators']['energy'][bound])+'}')
            half = next(c for c in report['diagnostics'] if c['name'] == 'late minus early: energy' and c['context'] == key)
            errorbar(axes[1, column], i, half['estimate'], '#77558b')
            for bound in ('mean', 'lower', 'upper'):
                macros.append('\\newcommand{\\Sampling'+prefix+'Half'+bound.capitalize()+'}{'+number(half['estimate'][bound])+'}')
            macros.append('\\newcommand{\\Sampling'+prefix+'HalfDecision}{'+('meets' if half['within_margin'] else 'does not meet')+'}')
            signed = [r for r in report['strain_conditions'] if r['condition'][:5] == key]
            for j, strain in enumerate(signed):
                shift = .12*(j+1)
                errorbar(axes[0, column], i+shift, strain['estimates']['cauchy'], '#b45c26', 's' if strain['condition'][-1] == .005 else '^')
        axes[0, column].set(title='Mishin '+state+' / primary response', ylabel='GPa')
        axes[1, column].axhspan(-.2, .2, color='#428054', alpha=.12)
        axes[1, column].axhline(0., color='black', linewidth=.7)
        axes[1, column].set(title='Late minus early / energy route', ylabel='GPa')
        for ax in axes[:, column]:
            ax.set_xticks(range(len(rows))); ax.set_xticklabels(labels, fontsize=8); ax.grid(axis='y', alpha=.2)
    for row in report['strain_conditions']:
        strain_table.append([condition(row['condition']), estimate(row['estimates']['cauchy']), estimate(row['estimates']['second_piola'])])
    fig.text(.5, .005, 'Blue circles: curvature; orange squares/triangles: strain h=0.005/0.0025. Green band: +/-0.2 GPa.',
        ha='center', fontsize=8)
    fig.tight_layout(rect=(0., .035, 1., 1.))
    pdf = PAPER/'copper-sampling-controls.pdf'; png = PAPER/'copper-sampling-controls.png'
    fig.savefig(pdf, metadata={'CreationDate': None, 'ModDate': None}); fig.savefig(png, dpi=180); plt.close(fig); outputs.extend((pdf, png))
    thermal_table = [['Condition', 'Energy C minus A (GPa)', 'Virial C minus A (GPa)', 'Analytic C minus A (GPa)']]
    for row in report['thermal_changes']:
        thermal_table.append([condition(row['condition']).replace(' A ', ' '),
            *(estimate(row['estimates'][route]) for route in ('energy', 'virial', 'analytic'))])
    for name, rows in (('responses', primary), ('moments', moments), ('strain', strain_table), ('thermal', thermal_table)):
        path = PAPER/'generated'/('copper-sampling-'+name+'.tex')
        path.write_text('\\begin{tabular}{l'+'r'*(len(rows[0])-1)+'}\n\\toprule\n'+
            '\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n', encoding='ascii'); outputs.append(path)
    path = PAPER/'generated/copper-sampling-diagnostics.tex'
    lines = [r'\begin{longtable}{>{\raggedright\arraybackslash}p{.20\linewidth}'
        r'>{\raggedright\arraybackslash}p{.34\linewidth}>{\raggedright\arraybackslash}p{.29\linewidth}l}',
        r'\caption{All registered pointwise diagnostic contrasts. Each interval retains eight reused parent clusters. '
        r'The margin column requires the whole interval within $\pm0.2$ GPa; a zero-containing interval alone does not establish equivalence. '
        r'The small strain-amplitude contrast retains six decimal places; other rows show three, with full precision in the CSV.}'
        r'\label{tab:si-sampling-diagnostics}\\', r'\toprule',
        r'Condition & Contrast & GPa: mean [interval] & Margin \\', r'\midrule\endfirsthead',
        r'\toprule', r'Condition & Contrast & GPa: mean [interval] & Margin \\', r'\midrule\endhead']
    csv_path = PAPER/'copper-sampling-diagnostics.csv'
    with csv_path.open('w', newline='', encoding='ascii') as stream:
        writer = csv.writer(stream, lineterminator='\n'); writer.writerow(('condition', 'contrast', 'mean_GPa', 'lower_GPa', 'upper_GPa', 'within_0.2_GPa'))
        for row in report['diagnostics']:
            label = row['name'].replace(' minus ', ' $-$ ').replace('prefix160', '160-ps prefix').replace('prefix320', '320-ps prefix')
            label = label.replace('source ', '').replace('curvature ', '')
            digits = 6 if row['name'] == 'h .0025 minus .005 strain' else 3
            lines.append(' & '.join((condition(row['context']), label, estimate(row['estimate'], digits), 'yes' if row['within_margin'] else 'no'))+r' \\')
            v = row['estimate']; writer.writerow((condition(row['context']), row['name'], v['mean'], v['lower'], v['upper'], row['within_margin']))
    lines.extend((r'\bottomrule', r'\end{longtable}')); path.write_text('\n'.join(lines)+'\n', encoding='ascii'); outputs.extend((path, csv_path))
    families = {'new native minus original native window': 'OriginalDifference',
        'cadence 1.0 minus 0.05 ps: energy': 'OnePsCadenceDifference',
        'NH minus Langevin': 'SamplerDifference', '1 fs minus 2 fs': 'TimestepDifference',
        'h .0025 minus .005 strain': 'AmplitudeDifference',
        'N2048 minus N864 curvature': 'SizeDifference', 'N2048 minus N864 strain': 'StrainSizeDifference'}
    for row in report['diagnostics']:
        family = families.get(row['name'])
        if row['name'] == 'source energy curvature minus source strain':
            family = 'FineResidual' if row['context'][-1] == .0025 else 'BaseResidual'
        if family is None:
            continue
        prefix = macro_key(row['context'])+family
        digits = 6 if family == 'AmplitudeDifference' else 3
        for bound in ('mean', 'lower', 'upper'):
            macros.append('\\newcommand{\\Sampling'+prefix+bound.capitalize()+'}{'+number(row['estimate'][bound], digits)+'}')
        macros.append('\\newcommand{\\Sampling'+prefix+'ZeroDecision}{'+decision(row['estimate'])+'}')
        macros.append('\\newcommand{\\Sampling'+prefix+'MarginDecision}{'+('meets' if row['within_margin'] else 'does not meet')+'}')
    macros.extend(('\\newcommand{\\SamplingDiagnostics}{'+str(len(report['diagnostics']))+'}',
        '\\newcommand{\\SamplingDiagnosticsWithinMargin}{'+str(sum(r['within_margin'] for r in report['diagnostics']))+'}'))
    path = PAPER/'generated/copper-sampling-numbers.tex'; path.write_text('\n'.join(macros)+'\n', encoding='ascii'); outputs.append(path)
    evidence = dict(input_sha256={name: digest(DATA/name) for name in ('analysis.json', 'evidence.json', 'verification.json')},
        generator_sha256=digest(__file__), output_sha256={str(p.relative_to(PAPER)): digest(p) for p in outputs},
        production_validation_sha256=digest(production_path),
        rendering=dict(numpy=np.__version__, matplotlib=matplotlib.__version__, font_family='DejaVu Sans'), scope=report['scope'])
    write_json(PAPER/'copper-sampling-evidence.json', evidence); return evidence


if __name__ == '__main__':
    generate()

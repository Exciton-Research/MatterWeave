#!/usr/bin/env python3
"""Generate materials figures and tables from the verified fresh confirmation."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); PAPER = ROOT/'paper'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.research_followup import digest, write_json

DATA = ROOT/'benchmarks/results/copper-ensemble'
MODELS = dict(u3='Universal-3', mishin='Mishin EAM1')
ENGINES = dict(native='MatterWeave', lammps='LAMMPS')
COLORS = dict(u3='#2478a5', mishin='#b45c26')


def number(value, digits=3):
    rounded = round(value, digits)
    return f'{0.0 if rounded == 0 else rounded:.{digits}f}'


def estimate(value, digits=3):
    if value is None:
        return '--'
    return number(value['mean'], digits)+' ['+number(value['lower'], digits)+', '+number(value['upper'], digits)+']'


def table(name, columns, rows):
    text = '\\begin{tabular}{'+columns+'}\n\\toprule\n'+'\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n'
    (PAPER/'generated'/('copper-ensemble-'+name+'.tex')).write_text(text, encoding='ascii')


def save(fig, name):
    fig.savefig(PAPER/('copper-ensemble-'+name+'.pdf'), metadata={'CreationDate':None, 'ModDate':None})
    fig.savefig(PAPER/('copper-ensemble-'+name+'.png'), dpi=180)
    plt.close(fig)


def errorbar(ax, x, value, **kwargs):
    return ax.errorbar(x, value['mean'], yerr=[[value['mean']-value['lower']], [value['upper']-value['mean']]], capsize=3, **kwargs)


def paths_figure(report):
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 6.0))
    for column, (model, label) in enumerate(MODELS.items()):
        ax = axes[0, column]
        for engine, color, shift in (('native', '#2478a5', -.045), ('lammps', '#b45c26', .045)):
            path = next(p for p in report['paths'] if p['model'] == model and p['engine'] == engine)
            for convention, offset, marker in (('cauchy', -.12, 'o'), ('second_piola', .12, 's')):
                for i, corner in enumerate('ABCD'):
                    errorbar(ax, i+offset+shift, path[convention]['states'][corner], color=color, fmt=marker,
                        markersize=4, mfc=color if convention == 'cauchy' else 'white',
                        label=ENGINES[engine]+' / '+('Cauchy' if convention == 'cauchy' else 'second Piola') if i == 0 else None)
        ax.set(title=label, ylabel='Shear response (GPa)', xticks=range(4), xticklabels=['A', 'B', 'C', 'D'])
        ax.grid(alpha=.18)
        ax = axes[1, column]
        for engine, color, shift in (('native', '#2478a5', -.045), ('lammps', '#b45c26', .045)):
            path = next(p for p in report['paths'] if p['model'] == model and p['engine'] == engine)
            for convention, offset, marker in (('cauchy', -.12, 'o'), ('second_piola', .12, 's')):
                for i, route in enumerate(('original', 'reverse')):
                    value = path[convention]['volume_fractions'][route]
                    if value is not None:
                        errorbar(ax, i+offset+shift, value, color=color, fmt=marker, markersize=4,
                                 mfc=color if convention == 'cauchy' else 'white')
        ax.set(ylabel='Volume change / total shear change', xticks=[0, 1], xticklabels=['Heat, then dilate', 'Dilate, then heat'])
        ax.tick_params(axis='x', labelsize=8); ax.grid(alpha=.18)
    axes[0, 0].legend(fontsize=6, loc='best')
    fig.tight_layout(); save(fig, 'paths')


def experiment_figure(report, reference):
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.2))
    values = {r['temperature_K']:r['C44_GPa'] for r in reference['rows']}
    for model, label in MODELS.items():
        for engine, marker in (('native', 'o'), ('lammps', 'x')):
            path = next(p for p in report['paths'] if p['model'] == model and p['engine'] == engine)['cauchy']
            means = []
            for corner, temperature in (('A', 300), ('C', 600)):
                value = path['states'][corner]; means.append(value['mean'])
                errorbar(axes[0], temperature, value, color=COLORS[model], fmt=marker,
                         label=label+' / '+ENGINES[engine] if corner == 'A' else None)
            axes[0].plot([300, 600], means, color=COLORS[model], linewidth=.7, linestyle='-' if engine == 'native' else ':')
            errorbar(axes[1], list(MODELS).index(model)+(-.07 if engine == 'native' else .07), path['contrasts']['total'],
                     color=COLORS[model], fmt=marker)
    axes[0].plot([300, 600], [values[300], values[600]], 'kD--', markersize=4, label='Chang--Himmel report (smoothed)')
    axes[1].axhline(values[600]-values[300], color='black', linestyle='--', label='Experimental nominal change')
    axes[0].set(xlabel='Temperature (K)', ylabel='Own-volume shear response (GPa)', xticks=[300, 600], xlim=(280, 620))
    axes[1].set(ylabel='600 K minus 300 K (GPa)', xticks=[0, 1], xticklabels=list(MODELS.values()))
    axes[0].legend(fontsize=6); axes[1].legend(fontsize=6)
    for ax in axes:
        ax.grid(alpha=.18)
    fig.tight_layout(); save(fig, 'experiment')


def convergence_figure(report, shell=False):
    fig, axes = plt.subplots(4, 2, figsize=(6.9, 8.0))
    ap = report['analysis_protocol']; h = str(ap['primary_increment']); width = str(ap['primary_shell_halfwidth_A'])
    for ax, row in zip(axes.flat, report['conditions']):
        meta = row['condition']; estimates = row['estimators']
        if shell:
            curves = [('Analytic + boundary', estimates['shell'], '#2478a5', 'o')]
            refs = [('Energy, primary h', estimates['energy'][h]['total'], '#b45c26'),
                    ('Virial, primary h', estimates['virial'][h]['total'], '#77558b')]
        else:
            curves = [('Energy difference', estimates['energy'], '#2478a5', 'o'),
                      ('Virial difference', estimates['virial'], '#b45c26', 's')]
            refs = [('Analytic + primary shell', estimates['shell'][width]['total'], '#77558b')]
        refs += [('MatterWeave strain', row['strain']['native']['cauchy'], '#428054'),
                 ('LAMMPS strain', row['strain']['lammps']['cauchy'], '#777777')]
        for label, records, color, marker in curves:
            keys = sorted(records, key=float); points = [records[k]['total'] for k in keys]
            ax.errorbar(list(map(float, keys)), [v['mean'] for v in points],
                yerr=[[v['mean']-v['lower'] for v in points], [v['upper']-v['mean'] for v in points]],
                fmt=marker+'-', markersize=3, capsize=2, color=color, label=label)
        for label, value, color in refs:
            ax.axhline(value['mean'], color=color, linestyle='--', linewidth=.7, label=label)
            ax.axhspan(value['lower'], value['upper'], color=color, alpha=.1)
        ax.set(xscale='log', ylabel='GPa', title=MODELS[meta['model']]+' / '+meta['corner'],
               xlabel='Shell half width (angstrom)' if shell else 'Shear increment (dimensionless)')
        ax.grid(alpha=.15); ax.tick_params(labelsize=7)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, loc='upper center', ncol=3)
    fig.tight_layout(rect=(0, 0, 1, .94)); save(fig, 'shells' if shell else 'increments')


def components_figure(report):
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.4))
    labels = dict(affine='Affine', fluctuation='Fluctuation', regular='Regular', cutoff_boundary='Boundary')
    palette = dict(affine='#2478a5', regular='#2478a5', cutoff_boundary='#b45c26', fluctuation='#77558b')
    for ax, row in zip(axes, report['component_paths']):
        positions = []; names = []; index = 0
        for route in ('energy', 'analytic'):
            contrast = row[route]['contrasts']['total']
            for component in row[route]['component_order']:
                errorbar(ax, index, contrast['components'][component], fmt='o', color=palette[component])
                positions.append(index); names.append(route.capitalize()+'\n'+labels[component]); index += 1
        ax.axhline(0, color='black', linewidth=.7)
        ax.set(title=MODELS[row['model']], ylabel='Component change C minus A (GPa)', xticks=positions)
        ax.set_xticklabels(names, fontsize=6); ax.grid(alpha=.18)
    fig.tight_layout(); save(fig, 'components')


def tables(report, reference):
    main = [['Model', 'Stress', r'$\Delta G$', r'$f_V$ original', r'$f_V$ reverse', r'$I$']]
    full = [['Model / engine', 'Stress', 'A', 'B', 'C', 'D']]
    fractions = [['Model / engine', 'Stress', r'$\Delta G$', r'$f_V$ original', r'$f_V$ reverse', r'$I$']]
    macros = []
    expansion_rows = [['Model / engine', r'$\bar a_{300}$ (angstrom)', r'$\bar a_{600}$ (angstrom)', r'$\alpha_{300:600}$ ($10^{-6}$ K$^{-1}$)']]
    for row in report['expansion']:
        value = row['coefficient_per_K']
        scaled = {key:value[key]*1e6 for key in ('mean', 'lower', 'upper')}
        expansion_rows.append([MODELS[row['model']]+' / '+ENGINES[row['engine']],
            f"{value['low_lattice_A']:.6f}", f"{value['high_lattice_A']:.6f}", estimate(scaled)])
        prefix = ('UThree' if row['model'] == 'u3' else 'Mishin')+('Native' if row['engine'] == 'native' else 'Source')
        for bound in ('mean', 'lower', 'upper'):
            macros.append('\\newcommand{\\Ensemble'+prefix+'Alpha'+bound.capitalize()+'}{'+f'{scaled[bound]:.3f}'+'}')
    table('expansion', 'lrrr', expansion_rows)
    for row in report['paths']:
        prefix = ('UThree' if row['model'] == 'u3' else 'Mishin')+('Native' if row['engine'] == 'native' else 'Source')
        for convention, label in (('cauchy', 'Cauchy'), ('second_piola', 'Piola')):
            response = row[convention]
            values = [estimate(response['contrasts']['total']), estimate(response['volume_fractions']['original']),
                      estimate(response['volume_fractions']['reverse']), estimate(response['contrasts']['mixed_difference'])]
            fractions.append([MODELS[row['model']]+' / '+ENGINES[row['engine']], label, *values])
            if row['engine'] == 'native':
                main.append([MODELS[row['model']], label, *values])
            full.append([MODELS[row['model']]+' / '+ENGINES[row['engine']], label,
                         *[estimate(response['states'][key]) for key in 'ABCD']])
            quantities = dict(Total=response['contrasts']['total'], Interaction=response['contrasts']['mixed_difference'],
                Original=response['volume_fractions']['original'], Reverse=response['volume_fractions']['reverse'],
                Heating=response['contrasts']['temperature_at_cold_volume'], Dilation=response['contrasts']['volume_at_warm_temperature'],
                A=response['states']['A'], C=response['states']['C'])
            for quantity, value in quantities.items():
                for bound in ('mean', 'lower', 'upper'):
                    text = '--' if value is None else number(value[bound])
                    macros.append('\\newcommand{\\Ensemble'+prefix+label+quantity+bound.capitalize()+'}{'+text+'}')
    table('main', 'llrrrr', main); table('states', 'llrrrr', full); table('paths', 'llrrrr', fractions)
    ap = report['analysis_protocol']; h = str(ap['primary_increment']); width = str(ap['primary_shell_halfwidth_A'])
    methods = [['Model / state', 'Strain', 'Energy', 'Virial', 'Analytic + shell']]
    sampling = [['Model / state', r'$T$ (K)', r'$P$ (GPa)', 'Variance ratio', 'Centering (GPa)']]
    halves = [['Model / state', 'Strain', 'Energy', 'Virial', 'Analytic + shell']]
    checks = [['Model / state', 'Check', 'Paired difference (GPa)', 'Within margin']]
    agreement = [['Model / state', 'Native minus source strain', 'Energy minus strain', 'Virial minus strain', 'Analytic minus strain']]
    crossings = [['Model / state', 'h', 'Crossing configurations', 'Bulk minus termwise (GPa)']]
    occupancy = [['Model / state', 'Half width (angstrom)', 'Pair observations', 'Boundary (GPa)']]
    for row in report['conditions']:
        meta = row['condition']; label = MODELS[meta['model']]+' / '+meta['corner']
        primary = [row['estimators'][route][width if route == 'shell' else h] for route in ('energy', 'virial', 'shell')]
        methods.append([label, estimate(row['strain']['native']['cauchy']), *[estimate(v['total']) for v in primary]])
        halves.append([label, estimate(row['strain']['native']['half_difference']), *[estimate(v['half_difference']) for v in primary]])
        sampling.append([label, estimate(row['thermal']['native']['internal_temperature']),
            estimate(row['thermal']['native']['pressure']), estimate(row['thermal']['native']['kinetic_variance_ratio']), estimate(row['centering'])])
        for index, value in enumerate(row['checks']):
            checks.append([label, str(index+1), estimate(value['estimate'], digits=5), 'Yes' if value['within_margin'] else 'Not established'])
        agreement.append([label, estimate(row['strain']['native_minus_source']), *[estimate(row['method_minus_strain'][route]) for route in ('energy', 'virial', 'shell')]])
        prefix = ('UThree' if meta['model'] == 'u3' else 'Mishin')+meta['corner']
        for route, route_label in (('energy', 'Energy'), ('virial', 'Virial'), ('shell', 'Analytic')):
            for bound in ('mean', 'lower', 'upper'):
                macros.append('\\newcommand{\\Ensemble'+prefix+route_label+'MinusStrain'+bound.capitalize()+'}{'+number(row['method_minus_strain'][route][bound])+'}')
        for increment, value in row['estimators']['energy'].items():
            crossings.append([label, increment, str(sum(value['crossing_configurations']))+' / 384', estimate(value['bulk_minus_termwise'])])
        for increment, value in row['estimators']['shell'].items():
            occupancy.append([label, increment, str(sum(value['pair_observations'])), estimate(value['boundary'])])
    for name, columns, rows in (('methods', 'lrrrr', methods), ('sampling', 'lrrrr', sampling), ('halves', 'lrrrr', halves),
                                ('checks', 'llrl', checks), ('agreement', 'lrrrr', agreement), ('crossings', 'lllr', crossings), ('occupancy', 'lllr', occupancy)):
        # Long diagnostics are split by model to fit ordinary portrait pages.
        if name in ('checks', 'crossings', 'occupancy'):
            for model, label in MODELS.items():
                table(name+'-'+model, columns, [rows[0]]+[r for r in rows[1:] if r[0].startswith(label)])
        else:
            table(name, columns, rows)
    component_rows = [['Model / route', 'Component', r'$B-A$', r'$C-B$', r'$C-A$', 'Share of C--A']]
    for row in report['component_paths']:
        for route in ('energy', 'analytic'):
            result = row[route]['contrasts']
            for component in row[route]['component_order']:
                component_rows.append([MODELS[row['model']]+' / '+route, component.replace('_', ' '),
                    *[estimate(result[name]['components'][component]) for name in ('temperature_at_cold_volume', 'volume_at_warm_temperature', 'total')],
                    estimate(result['total']['shares_of_total_change'][component])])
                prefix = ('UThree' if row['model'] == 'u3' else 'Mishin')+route.capitalize()+''.join(part.capitalize() for part in component.split('_'))
                for quantity, values in (('Change', result['total']['components'][component]), ('Share', result['total']['shares_of_total_change'][component])):
                    for bound in ('mean', 'lower', 'upper'):
                        macros.append('\\newcommand{\\Ensemble'+prefix+quantity+bound.capitalize()+'}{'+('--' if values is None else number(values[bound]))+'}')
    table('components', 'llrrrr', component_rows)
    independent = [['Model / engine', 'Stress', 'A', 'B', 'C', 'D']]
    for row in report['independent_replication']:
        for convention, values in row['state_changes'].items():
            independent.append([MODELS[row['model']]+' / '+ENGINES[row['engine']], 'Cauchy' if convention == 'cauchy' else 'Piola',
                                *[estimate(values[key]) for key in 'ABCD']])
    table('replication', 'llrrrr', independent)
    exp = {r['temperature_K']:r['C44_GPa'] for r in reference['rows']}
    comparison = [['Model / engine', '300-K model minus report', '600-K model minus report', 'Change minus report']]
    reference_differences = []
    for row in report['paths']:
        response = row['cauchy']; differences = []
        for quantity, fixed in ((response['states']['A'], exp[300]), (response['states']['C'], exp[600]), (response['contrasts']['total'], exp[600]-exp[300])):
            differences.append({key:quantity[key]-fixed for key in ('mean', 'lower', 'upper')})
        comparison.append([MODELS[row['model']]+' / '+ENGINES[row['engine']], *[estimate(v) for v in differences]])
        prefix = ('UThree' if row['model'] == 'u3' else 'Mishin')+('Native' if row['engine'] == 'native' else 'Source')
        for quantity, values in zip(('Cold', 'Warm', 'Change'), differences):
            for bound in ('mean', 'lower', 'upper'):
                macros.append('\\newcommand{\\Ensemble'+prefix+'Reference'+quantity+'Difference'+bound.capitalize()+'}{'+number(values[bound])+'}')
        reference_differences.append(dict(model=row['model'], engine=row['engine'], differences_GPa=differences,
            note='Intervals propagate model parent uncertainty only. Smoothed reference uncertainties have unspecified coverage and endpoint covariance; no combined model-experiment confidence interval is claimed.'))
    table('experiment', 'lrrr', comparison)
    macros.append('\\newcommand{\\EnsembleConvergedStates}{'+str(sum(r['cross_route_diagnostic_passed'] for r in report['conditions']))+'}')
    macros.append('\\newcommand{\\EnsembleProtocolStates}{'+str(sum(r['declared_protocol_diagnostic_passed'] for r in report['conditions']))+'}')
    (PAPER/'generated/copper-ensemble-numbers.tex').write_text('\n'.join(macros)+'\n', encoding='ascii')
    return reference_differences


def main():
    verification = json.loads((DATA/'verification.json').read_text())
    if (not verification['passed'] or not verification['exact_reanalysis'] or verification['matched_pairs'] != 224 or
            verification['configurations_recomputed'] != 5184 or verification['source_controls']['evaluations'] != 960):
        raise ValueError('Complete configuration and source verification is required before producing manuscript figures')
    report = json.loads((DATA/'analysis.json').read_text())
    reference_path = PAPER/'reference-data/chang-himmel-1966-c44.json'; reference = json.loads(reference_path.read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8, 'axes.titlesize':9,
                         'pdf.fonttype':42, 'ps.fonttype':42})
    differences = tables(report, reference)
    cancellation_path = ROOT/'benchmarks/results/copper-cancellation-control/results.json'
    cancellation = json.loads(cancellation_path.read_text())
    cancellation_rows = [['Earlier state', 'Regular', 'Virial', 'Termwise energy', 'Earlier native energy', 'Earlier source energy', 'Crossings']]
    for row in cancellation['results']:
        value = row['increments']['1e-06']
        state_label = row['label'].replace('-', ' ')+f" / {row['step']*.002:g} ps"
        cancellation_rows.append([state_label, f"{row['regular_GPa']:.6f}",
            *[f'{value[key]:.6f}' for key in ('virial_GPa', 'energy_termwise_GPa', 'earlier_native_bulk_GPa', 'earlier_source_bulk_GPa')],
            str(value['crossing_pairs'])])
    table('cancellation', 'lrrrrrr', cancellation_rows)
    paths_figure(report); experiment_figure(report, reference); convergence_figure(report); convergence_figure(report, shell=True); components_figure(report)
    outputs = sorted([*PAPER.glob('copper-ensemble-*.pdf'), *PAPER.glob('copper-ensemble-*.png'), *PAPER.glob('generated/copper-ensemble-*.tex')])
    write_json(PAPER/'copper-ensemble-evidence.json', dict(source_evidence_sha256=digest(DATA/'evidence.json'),
        input_sha256={name:digest(DATA/name) for name in ('analysis.json', 'verification.json', 'oracle.json')},
        reference_sha256=digest(reference_path), generator_sha256=digest(__file__),
        cancellation_control_sha256=digest(cancellation_path),
        environment=dict(python=sys.version, numpy=np.__version__, matplotlib=matplotlib.__version__,
                         font_family='DejaVu Sans'),
        output_sha256={str(path.relative_to(PAPER)):digest(path) for path in outputs},
        experimental_differences=differences, scope='Complete fresh confirmation. Every condition and numerical diagnostic retained. '
        'Experimental markers are smoothed author-report values with separately qualified uncertainty; fitted model parameters are unchanged.'))
    print('Generated all fresh-cohort figures, tables and numeric statements from verified evidence.')


if __name__ == '__main__':
    main()

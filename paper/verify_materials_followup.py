#!/usr/bin/env python3
"""Check complete follow-up evidence and every paper diagnostic against data."""

from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

import fitz

from benchmarks.publish_materials_followup import verify_inputs
from benchmarks.system_studies import ROOT,digest


def load(path):return json.loads(path.read_text())


def normalize(text):return re.sub(r'[^a-z0-9.]','',unicodedata.normalize('NFKD',text).lower())


def main():
    data=ROOT/'benchmarks/results/materials-followup';media=ROOT/'docs/media/materials-followup'
    env,source_env,controls=verify_inputs(data)
    checked=0
    for path in (data/'verification.json',media/'verification.json'):
        receipt=load(path)
        if not receipt['passed']:raise ValueError('Evidence integrity check failed')
        for relative,sha in receipt['artifacts'].items():
            if digest(path.parent/relative)!=sha:raise ValueError('Published observation changed: '+relative)
            checked+=1
        for relative,sha in receipt['programs'].items():
            if digest(ROOT/relative)!=sha:raise ValueError('Published producer changed: '+relative)
    if len(list((data/'native').glob('*/final-checkpoint.npz')))!=96:
        raise ValueError('Missing native final checkpoints')
    if len(list((data/'initial-native-parents').glob('*/final-checkpoint.npz')))!=16:
        raise ValueError('Missing initial salt restart parents')
    reports={f:load(data/(f+'.json')) for f in ('argon','polymer','silicon','salt')}
    if [reports[f]['trajectories'] for f in reports]!=[32,32,16,16]:raise ValueError('Incomplete native cohorts')
    source=load(data/'salt-source.json')
    if source['trajectories']!=32:raise ValueError('Incomplete source cohort')
    for report in list(reports.values())+[source]:
        if report['analysis_program_sha256']!=digest(ROOT/'benchmarks/analyze_materials_followup.py'):
            raise ValueError('Analysis producer changed')
    decisions=load(data/'decisions.json');primary=decisions['primary']
    if len(primary)!=4 or len(decisions['all'])!=22:raise ValueError('Declared comparison missing')
    movies=load(media/'verification.json')['movies']
    if {m['name'] for m in movies}!=set(reports):raise ValueError('Missing selected recorded trajectory')
    plan=load(media/'plan.json')
    for item in plan:
        if digest(ROOT/item['source'])!=item['source_sha256']:raise ValueError('Movie source changed')
        if item['seed']!=(202612071 if item['name']=='salt' else 202612081):raise ValueError('Movie cohort changed')
        if item['time_unit']!=('tau' if item['name']=='polymer' else 'ps'):raise ValueError('Movie unit changed')
    required=[f'{d["contrast"][k]:.4g}' for d in decisions['all'] for k in ('mean','low','high')]
    si=next(s for s in reports['silicon']['states'] if s['side']==3 and s['target']==295.65)
    required += [f'{si["observations"]["lattice_A"][k]:.5g}' for k in ('mean','low','high')]
    for row in reports['silicon']['states']+reports['salt']['states']:
        required += [f'{row["observations"]["temperature"][k]:.4g}' for k in ('mean','low','high')]
        required += [f'{row["observations"]["pressure"][k]*1.6021765e6:.4g}' for k in ('mean','low','high')]
    for row in source['states']:
        required += [f'{row["observations"][field][k]:.4g}' for field in ('temperature','pressure_bar') for k in ('mean','low','high')]
    for row in reports['salt']['states']+source['states']:
        obs=row.get('structure',row['observations'])
        required += [f'{obs[field][k]:.4g}' for field in ('unlike_coordination','crystal_order') for k in ('mean','low','high')]
    for row in reports['salt']['states']:
        if row['side']==4:required += [f'{row["observations"]["density_g_cm3"][k]:.5g}' for k in ('mean','low','high')]
    for row in controls['parents']:required.append(f'{max(r["max_force"] for r in row["matched"]):.4g}')
    for family,keys in (('silicon',('lattice_A','tetrahedral_order')),('salt',('density_g_cm3','unlike_coordination'))):
        row=next(r for r in reports[family]['temperature_response'] if r['side']==(3 if family=='silicon' else 4))
        required += [f'{row["high_minus_low"][key][k]:.5g}' for key in keys for k in ('mean','low','high')]
    row=next(r for r in source['temperature_response'] if r['side']==4 and r['grid']=='doubled')
    required += [f'{row["high_minus_low"]["density_g_cm3"][k]:.5g}' for k in ('mean','low','high')]
    pdf=ROOT/'paper/materials-followup.pdf';document=fitz.open(pdf)
    text='\n'.join(page.get_text() for page in document);plain=normalize(text)
    if len(document)<7 or '\ufffd' in text:raise ValueError('Incomplete PDF layout or extraction')
    for value in required:
        if normalize(value) not in plain:raise ValueError('PDF omits observed interval value '+value)
    for phrase in ('80 fresh','sixteen refined-mesh','32 LAMMPS salt control trajectories',
        'zero new independent native salt parents','no multiplicity correction',
        'different preparations/windows','age and mesh together','original coarse salt force failures remain failures',
        'not isolate polarization','Unselected native coordinate histories remain locally retained',
        'No transport coefficient','no optional stopping'):
        if normalize(phrase) not in plain:raise ValueError('PDF omits scope statement: '+phrase)
    expected='new endpoint numerical guards '+('pass' if controls['passed'] else 'do not all pass')
    if normalize(expected) not in plain:raise ValueError('Numerical outcome is misstated')
    for cohort,rows in (('native density-window',reports['salt']['decisions']),
                        ('paired source-grid',source['decisions'])):
        counts=Counter(row['status'] for row in rows)
        expected=(f'four {cohort} checks are {counts["within_margin"]} within margin, '
            f'{counts["beyond_margin"]} beyond margin and {counts["inconclusive"]} inconclusive')
        if normalize(expected) not in plain:raise ValueError('Salt uncertainty outcome is misstated: '+cohort)
    log=(ROOT/'paper/materials-followup.log').read_text()
    if any(s in log for s in ('Overfull','Underfull','undefined references')):
        raise ValueError('Resolve PDF layout or reference warnings')
    protected={'paper/materials-campaign.pdf':'3bbfa325f66a92ff26f21b0861a91a69d3e318e49cea687462c370d37dacb607',
               'paper/system-expansion.pdf':'cae0ce9dbe4b18d95ce23c267482950ed3f5c83c721afaa6b20c93667f355392'}
    for relative,sha in protected.items():
        if digest(ROOT/relative)!=sha:raise ValueError('Historical report changed')
    inputs=[data/'verification.json',media/'verification.json',ROOT/'paper/generate_materials_followup.py',
            ROOT/'paper/verify_materials_followup.py',ROOT/'paper/materials-followup.tex',
            ROOT/'docs/materials-followup-results.md',ROOT/'docs/materials-followup.md']
    receipt=dict(passed=True,pdf_sha256=digest(pdf),pages=len(document),checked_artifacts=checked,
        native_trajectories=96,fresh_native_trajectories=80,source_trajectories=32,
        source_seed_groups_per_state=4,
        salt_thermal_continuations=16,new_independent_native_salt_parents=0,
        native_modules=len(env['native_modules']),restorable_native_checkpoints=112,
        targeted_practical_comparisons=4,targeted_outcomes=dict(Counter(d['status'] for d in primary)),
        all_declared_comparisons=22,endpoint_numerical_guards_passed=controls['passed'],
        native_salt_window_outcomes=dict(Counter(d['status'] for d in reports['salt']['decisions'])),
        source_grid_outcomes=dict(Counter(d['status'] for d in source['decisions'])),
        recorded_movies=4,layout_warnings=False,measured_values_found=required,
        protected_reports_unchanged=protected,inputs={str(p.relative_to(ROOT)):digest(p) for p in inputs},
        scope='Anonymous scientific working manuscript. Evidence identity and PDF checks are not peer review, acceptance or universal force-field validation.')
    (ROOT/'paper/materials-followup-verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('measured_values_found','inputs','protected_reports_unchanged')},indent=2))


if __name__=='__main__':main()

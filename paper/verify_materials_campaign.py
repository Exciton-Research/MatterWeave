#!/usr/bin/env python3
"""Check the fresh-material PDF, producer identity and published evidence."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import fitz

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ('argon', 'silicon', 'salt', 'water', 'polymer')


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(value):
    return re.sub(r'[^a-z0-9.]', '', unicodedata.normalize('NFKD', value).lower())


def main():
    data = ROOT/'benchmarks/results/materials-campaign'
    media = ROOT/'docs/media/materials-campaign'
    manifests = [data/'verification.json', media/'verification.json']
    checked = 0
    for path in manifests:
        note = load(path)
        if not note['passed']:
            raise ValueError('Evidence verification failed: '+str(path))
        for relative, sha in note['artifacts'].items():
            if digest(path.parent/relative) != sha:
                raise ValueError('Evidence artifact changed: '+relative)
            checked += 1
        for relative, sha in note.get('programs', {}).items():
            if digest(ROOT/relative) != sha:
                raise ValueError('Evidence producer changed: '+relative)
    note = load(manifests[0])
    if note['thermal_trajectories'] != 92 or set(note['families']) != set(FAMILIES):
        raise ValueError('Incomplete material collection')
    environment = load(data/'environment.json')
    protocol = load(data/'protocol.json')
    for recorded, source in (('protocol.json', 'materials-campaign-protocol.json'),
                             ('reference.json', 'materials-campaign-references.json'),
                             ('analysis-protocol.json', 'materials-analysis-protocol.json')):
        if digest(data/recorded) != digest(ROOT/'benchmarks'/source):
            raise ValueError('Recorded protocol/reference differs from the source')
    sources = dict(environment['programs'], **environment['native_modules'])
    for relative, sha in sources.items():
        if digest(ROOT/relative) != sha:
            raise ValueError('Producer source differs: '+relative)
    controls = {f:load(data/'controls'/(f+'.json')) for f in FAMILIES}
    if len(list(data.glob('*/final-checkpoint.npz'))) != 10:
        raise ValueError('Incorrect published numerical-control checkpoint count')
    for family, report in controls.items():
        if family != 'salt' and not report['passed']:
            raise ValueError('Numerical guards failed for '+family)
        if digest(ROOT/'benchmarks/materials_controls.py') != report['program_sha256']:
            raise ValueError('Numerical-control source changed')
        for branch in report['numerical']:
            target = protocol[family]['temperatures'][0]; seed = protocol['seeds'][0]
            checkpoint = data/f'{family}-s{branch["side"]}-T{target:g}-r{seed}-base/final-checkpoint.npz'
            if digest(checkpoint) != branch['source_sha256']:
                raise ValueError('Numerical-control checkpoint changed')
    # Verify that original numerical failures remain failures and that the
    # report distinguishes the separate refinement from the thermal cohort.
    original_failures = sum(not r['passed'] for r in controls['salt']['matched'])
    if controls['salt']['passed'] or original_failures != 4:
        raise ValueError('The four original salt source failures must remain explicit')
    refined_root = data/'controls/salt-refinement'
    refined = load(refined_root/'results.json')
    for key, path in (('program_sha256', ROOT/'benchmarks/materials_salt_refinement.py'),
                      ('controls_program_sha256', ROOT/'benchmarks/materials_controls.py'),
                      ('original_controls_sha256', data/'controls/salt.json'),
                      ('refinement_protocol_sha256', ROOT/'benchmarks/materials-salt-refinement-protocol.json')):
        if refined[key] != digest(path):
            raise ValueError('Salt refinement source or original evidence changed')
    if digest(refined_root/'protocol.json') != refined['refinement_protocol_sha256']:
        raise ValueError('Retained salt refinement protocol differs')
    for relative, sha in refined['artifacts'].items():
        if digest(refined_root/relative) != sha:
            raise ValueError('Salt refinement artifact changed: '+relative)
    for record in refined['matched']:
        if record['force_limit'] != protocol['checks']['source_force_physical']:
            raise ValueError('Salt refinement changed the original force bound')
    for branch in refined['numerical']:
        target = protocol['salt']['temperatures'][0]; seed = protocol['seeds'][0]
        checkpoint = data/f'salt-s{branch["side"]}-T{target:g}-r{seed}-base/final-checkpoint.npz'
        if digest(checkpoint) != branch['source_sha256']:
            raise ValueError('Refinement uses a different parent')
    static = load(data/'controls/static.json')
    if not static['passed']:
        raise ValueError('Analytic controls failed')
    reports = {f:load(data/(f+'.json')) for f in FAMILIES}
    for report in reports.values():
        if report['analysis_program_sha256'] != digest(ROOT/'benchmarks/analyze_materials_campaign.py'):
            raise ValueError('Analysis source differs from the recorded report')
    if [reports[f]['thermal_trajectories'] for f in FAMILIES] != [16, 16, 16, 28, 16]:
        raise ValueError('Incorrect family sampling counts')
    decisions = [d for f in FAMILIES for d in reports[f]['decisions']]
    if len(decisions) != 22:
        raise ValueError('A declared practical comparison is missing')
    statuses = Counter(d['status'] for d in decisions)
    movies = load(manifests[1])['movies']
    if {m['name'] for m in movies} != set(FAMILIES):
        raise ValueError('Incomplete recorded-movie collection')
    for movie in movies:
        unit = 'tau' if movie['name'] == 'polymer' else 'ps'
        if movie['frames'] < 81 or movie['time_unit'] != unit:
            raise ValueError('Movie frames or physical unit differ')
    silicon = max((s for s in reports['silicon']['states'] if s['target'] == 295.65),
                  key=lambda s:s['particles'])
    expected = [f"{static['silicon_eos']['lattice_A']:.7f}",
                f"{static['madelung']['absolute_error']:.4g}",
                f"{silicon['observations']['lattice_A']['mean']:.5g}"]
    for family, key in (('salt', 'density_g_cm3'), ('polymer', 'rg2')):
        largest = max(s['particles'] for s in reports[family]['states'])
        expected += [f"{s['observations'][key]['mean']:.5g}"
                     for s in reports[family]['states'] if s['particles'] == largest]
    expected += [f"{r['long_minus_short']['hbonds']['mean']:.5g}"
                 for r in reports['water']['cutoff_response']]
    expected += [f"{d['contrast']['mean']:.4g}" for d in decisions]
    expected += [f"{max(r['max_force'] for r in n['matched']):.4g}" for n in (controls['salt'], refined)]
    pdf = ROOT/'paper/materials-campaign.pdf'
    document = fitz.open(pdf)
    text = '\n'.join(page.get_text() for page in document)
    plain = normalize(text)
    if '\ufffd' in text or len(document) < 6:
        raise ValueError('PDF text or page count is incomplete')
    for value in expected:
        if normalize(value) not in plain:
            raise ValueError('PDF omits measured value '+value)
    for phrase in ('92 thermal trajectories', 'inconclusive', 'no multiplicity correction',
                   'Some finite-window temperature intervals exclude their thermostat targets',
                   'rather than exact convergence', 'locally retained',
                   'original salt force guard fails',
                   'original thermal salt trajectories were not rerun at the refined mesh',
                   'Author names and affiliations to be supplied'):
        if normalize(phrase) not in plain:
            raise ValueError('PDF omits scope statement: '+phrase)
    status_phrase = 'refined controls meet the unchanged bounds' if refined['passed'] else 'refined controls do not meet the unchanged bounds'
    if normalize(status_phrase) not in plain:
        raise ValueError('PDF misstates the refined salt numerical outcome')
    log = (ROOT/'paper/materials-campaign.log').read_text()
    if 'Overfull' in log or 'Underfull' in log or 'undefined references' in log:
        raise ValueError('Resolve PDF layout/reference warnings')
    inputs = [ROOT/'paper/generate_materials_campaign.py', ROOT/'paper/materials-campaign.tex',
              ROOT/'paper/verify_materials_campaign.py', *manifests,
              data/'README.md', data/'protocol.json', data/'reference.json', data/'analysis-protocol.json']
    inputs += [data/(f+suffix) for f in FAMILIES for suffix in ('.json', '.pdf')]
    receipt = dict(passed=True, pdf_sha256=digest(pdf), pages=len(document),
        checked_artifacts=checked, native_modules=len(environment['native_modules']),
        thermal_trajectories=92, independent_seed_groups_per_state=4,
        practical_decisions=len(decisions), practical_outcomes=dict(statuses),
        recorded_movies=len(movies), original_numerical_control_status={f:controls[f]['passed'] for f in FAMILIES},
        retained_original_salt_source_force_failures=original_failures,
        separate_salt_mesh_refinement_passed=refined['passed'],
        published_numerical_control_checkpoints=10,
        measured_values_found=expected, layout_warnings=False,
        inputs={str(p.relative_to(ROOT)):digest(p) for p in inputs},
        scope='Scientific working report with author/affiliation placeholders, not submitted or accepted. Evidence identity and PDF checks are not peer review or universal force-field validation.')
    (ROOT/'paper/materials-campaign-verification.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k != 'inputs'}, indent=2))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Verify submission artifacts while keeping author approval a separate gate."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import fitz

from generate_salt_submission import DATA, EVIDENCE, PACKAGE, ROOT, load, missing_metadata, sha, stat


def normalized(text):
    text = unicodedata.normalize('NFKD', text).replace('\u2212', '-').replace('\u2013', '-')
    return re.sub(r'\s+', '', text).lower()


def verify():
    report = load(DATA/'results.json')
    evidence = load(DATA/'verification.json')
    if not evidence['passed'] or report['analysis_sha256'] != sha(ROOT/'benchmarks/analyze_salt_submission.py'):
        raise ValueError('Retrospective analysis identity differs')
    for relative, digest in evidence['artifacts'].items():
        if sha(DATA/relative) != digest:
            raise ValueError('Derived artifact differs: '+relative)
    for relative, digest in evidence['inputs'].items():
        if sha(ROOT/relative) != digest:
            raise ValueError('Original input differs: '+relative)
    for relative, digest in report['scalar_sources'].items():
        if sha(ROOT/relative) != digest:
            raise ValueError('Original source scalar trace differs: '+relative)
    if report['new_trajectories'] != 0 or len(report['windows']) != 40:
        raise ValueError('Retrospective scope changed')
    claims = load(PACKAGE/'claims.json')
    if claims['central_intervals'] != report['central'] or claims['original_inconclusive'] != 7:
        raise ValueError('Claim map differs from the complete evidence')
    if claims['supporting_windows'] != 40 or claims['independent_source_groups_per_state'] != 4:
        raise ValueError('Window or independence claim changed')
    if any(row['relative_bias_percent']['high'] >= -1 for row in report['central']):
        raise ValueError('The data no longer support the central calibration-band statement')
    maximum_upper = max(row['relative_bias_percent']['high'] for row in report['windows'])
    if maximum_upper != claims['largest_secondary_upper_bias_percent'] or maximum_upper >= -1:
        raise ValueError('The data no longer support the stated window sensitivity result')
    documents = {}
    for stem in ('manuscript', 'supporting-information'):
        document = fitz.open(PACKAGE/(stem+'.pdf'))
        text = '\n'.join(page.get_text() for page in document)
        if len(document) < 3 or '\ufffd' in text:
            raise ValueError('Incomplete PDF: '+stem)
        log = (PACKAGE/(stem+'.log')).read_text()
        if any(word in log for word in ('Overfull', 'Underfull', 'undefined references', 'Citation `')):
            raise ValueError('Resolve layout or citation warnings: '+stem)
        documents[stem] = dict(pages=len(document), text=normalized(text), sha256=sha(PACKAGE/(stem+'.pdf')))
    main = documents['manuscript']['text']
    si = documents['supporting-information']['text']
    main_required = [f'{row[field][key]:.5g}' for row in report['central']
                     for field in ('density', 'relative_bias_percent') for key in ('mean', 'low', 'high')]
    for row in report['source']['mesh_response']:
        main_required.extend(f'{row["contrast"][k]:.5g}' for k in ('mean', 'low', 'high'))
    for row in report['native']['states']:
        if row['side'] == 4:
            main_required.extend(f'{row["observations"]["density_g_cm3"][k]:.5g}' for k in ('mean', 'low', 'high'))
    thermal = next(row for row in report['thermal_response'] if row['side'] == 4 and row['grid'] == 'doubled')
    main_required.extend(f'{thermal[field][k]:.5g}' for field in
                         ('slope_g_cm3_K', 'relative_bias_change_percentage_points') for k in ('mean', 'low', 'high'))
    main_required.append(f'{maximum_upper:.5g}')
    for value in main_required:
        if normalized(value) not in main:
            raise ValueError('Main PDF omits a signed result: '+value)
    si_required = []
    for row in report['original_decisions']['all']:
        si_required.extend(f'{row["contrast"][k]:.4g}' for k in ('mean', 'low', 'high'))
    for row in report['windows']:
        si_required.extend(f'{row["relative_bias_percent"][k]:.4g}' for k in ('mean', 'low', 'high'))
        si_required.extend(f'{row["observations"]["density_g_cm3"][k]:.4g}' for k in ('mean', 'low', 'high'))
    for row in report['native']['states']+report['source']['states']:
        si_required.extend(f'{row["observations"]["temperature"][k]:.4g}' for k in ('mean', 'low', 'high'))
        if 'pressure_bar' in row['observations']:
            si_required.extend(f'{row["observations"]["pressure_bar"][k]:.4g}' for k in ('mean', 'low', 'high'))
        else:
            si_required.extend(f'{row["observations"]["pressure"][k]*1.6021765e6:.4g}' for k in ('mean', 'low', 'high'))
        obs = row.get('structure', row['observations'])
        si_required.extend(f'{obs[field][k]:.4g}' for field in ('unlike_coordination', 'crystal_order') for k in ('mean', 'low', 'high'))
    for row in report['source_half_window']:
        si_required.extend(f'{row["late_minus_early"][k]:.4g}' for k in ('mean', 'low', 'high'))
    for row in load(EVIDENCE/'controls/results.json')['parents']:
        si_required.append(f'{max(v["max_force"] for v in row["matched"]):.4g}')
    for value in si_required:
        if normalized(value) not in si:
            raise ValueError('SI omits a signed diagnostic: '+value)
    for phrase in ('explicitly retrospective', 'not a simultaneous confidence statement',
                   'all four native density-window checks remain inconclusive',
                   'does not isolate induced polarization', 'four source seed groups',
                   'not a uniquely determined equilibrium force-field error',
                   'do not present density underprediction as a new discovery'):
        if re.sub(r'[^a-z0-9]', '', normalized(phrase)) not in re.sub(r'[^a-z0-9]', '', main):
            raise ValueError('Missing scientific limitation: '+phrase)
    for key in ('janz', 'shah', 'lu', 'malescio', 'lammps', 'grossfield'):
        if '\\bibitem{'+key+'}' not in (PACKAGE/'manuscript.tex').read_text():
            raise ValueError('Missing essential reference: '+key)
    protected = {
        'paper/materials-followup.pdf': 'af30e719f17a91967f908610bede95db8b47a480033dbd577e8f09bd43637d24',
        'paper/materials-campaign.pdf': '3bbfa325f66a92ff26f21b0861a91a69d3e318e49cea687462c370d37dacb607',
        'paper/system-expansion.pdf': 'cae0ce9dbe4b18d95ce23c267482950ed3f5c83c721afaa6b20c93667f355392'}
    for relative, digest in protected.items():
        if sha(ROOT/relative) != digest:
            raise ValueError('Historical report changed: '+relative)
    meta = load(PACKAGE/'authors.json')
    pending = missing_metadata(meta)
    if claims['author_items_pending'] != pending:
        raise ValueError('Regenerate documents after updating author metadata')
    files = [PACKAGE/(stem+suffix) for stem in ('manuscript', 'supporting-information') for suffix in ('.tex', '.pdf')]
    files += [PACKAGE/name for name in ('authors.json', 'claims.json', 'literature.json', 'cover-letter.md')]
    files += [ROOT/'paper'/name for name in ('generate_salt_submission.py', 'verify_salt_submission.py')]
    result = dict(technical_integrity_passed=True, ready_for_submission=not pending,
                  blocking_author_items=pending, target_journal=meta['target_journal'],
                  abstract_words=claims['abstract_words'], original_comparisons=22,
                  original_inconclusive=7, retrospective_windows=40,
                  new_trajectories=0, independent_source_groups_per_state=4,
                  signed_main_values_checked=len(main_required), signed_si_values_checked=len(si_required),
                  documents={key: {k: v for k, v in value.items() if k != 'text'} for key, value in documents.items()},
                  protected_reports=protected,
                  artifacts={str(p.relative_to(ROOT)): sha(p) for p in files},
                  analysis_verification_sha256=sha(DATA/'verification.json'),
                  scope='Artifact and consistency checks. Scientific review, authorship consent and editorial acceptance cannot be supplied by this program.')
    (PACKAGE/'readiness.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-ready', action='store_true')
    args = parser.parse_args()
    result = verify()
    print(json.dumps({key: value for key, value in result.items() if key not in ('artifacts', 'protected_reports')}, indent=2))
    if args.require_ready and not result['ready_for_submission']:
        parser.exit(2, 'Submission is not authorized: required author metadata or confirmations remain missing.\n')


if __name__ == '__main__':
    main()

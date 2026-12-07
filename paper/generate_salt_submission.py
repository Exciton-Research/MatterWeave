#!/usr/bin/env python3
"""Build the focused salt manuscript, SI and author-review submission files."""

from collections import Counter
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'paper/submission'
DATA = ROOT/'benchmarks/results/salt-submission'
EVIDENCE = ROOT/'benchmarks/results/materials-followup'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stat(value, digits=5):
    return (f'{value["mean"]:.{digits}g} '
            f'[{value["low"]:.{digits}g}, {value["high"]:.{digits}g}]')


def tex(value):
    return ''.join({'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%',
                    '_': r'\_', '#': r'\#', '$': r'\$', '{': r'\{',
                    '}': r'\}', '~': r'\textasciitilde{}',
                    '^': r'\textasciicircum{}'}.get(c, c) for c in str(value))


def missing_metadata(meta):
    missing = []
    authors = meta.get('authors', [])
    if not authors:
        missing.append('Author names, order and affiliations')
    for i, author in enumerate(authors):
        if not author.get('name') or not author.get('affiliations'):
            missing.append(f'Name or affiliations for author {i+1}')
    if '@' not in (meta.get('corresponding_author_email') or ''):
        missing.append('Corresponding-author email')
    for key, label in (('funding_statement', 'Funding statement'),
                       ('conflicts_statement', 'Competing-interest statement'),
                       ('contributions_statement', 'Author contributions'),
                       ('software_license', 'Confirmed software reuse license'),
                       ('data_license', 'Confirmed dataset reuse license')):
        if not meta.get(key):
            missing.append(label)
    for key, label in (
            ('all_authors_approve', 'Approval by every author'),
            ('originality_and_exclusive_submission_confirmed', 'Originality, prior-version compliance and exclusive-submission declaration'),
            ('references_and_scientific_claims_reviewed', 'Human author review of references and scientific claims'),
            ('ai_disclosure_reviewed', 'Review of the computational-assistance disclosure'),
            ('journal_choice_confirmed', 'Target-journal confirmation'),
            ('journal_instructions_reviewed', 'Final check of current journal instructions')):
        if meta.get(key) is not True:
            missing.append(label)
    if not re.fullmatch(r'[0-9a-f]{40}', meta.get('code_commit') or ''):
        missing.append('Immutable analysis-code revision')
    return missing


def rows_tex(rows):
    return '\n'.join(' & '.join(map(str, row))+r'\\' for row in rows)


def render(template, substitutions):
    value = template.read_text()
    for key, replacement in substitutions.items():
        value = value.replace('@@'+key+'@@', replacement)
    if re.search(r'@@[A-Z_]+@@', value):
        raise ValueError('Unresolved manuscript field in '+template.name)
    return '\n'.join(line.rstrip() for line in value.splitlines())+'\n'


def generate():
    report = load(DATA/'results.json')
    if report['analysis_sha256'] != sha(ROOT/'benchmarks/analyze_salt_submission.py'):
        raise ValueError('Regenerate the retrospective analysis before the manuscript')
    meta = load(PACKAGE/'authors.json')
    pending = missing_metadata(meta)
    lit = load(PACKAGE/'literature.json')
    central = report['central']
    old = load(ROOT/'benchmarks/results/materials-campaign/controls/salt.json')
    old_fine = load(ROOT/'benchmarks/results/materials-campaign/controls/salt-refinement/results.json')
    guards = load(EVIDENCE/'controls/results.json')
    salt = load(EVIDENCE/'salt-thermal-protocol.json')['salt']
    evidence_commit = report['protocol']['evidence_commit']
    evidence_url = 'https://github.com/Exciton-Research/MatterWeave/tree/'+evidence_commit+'/benchmarks/results/materials-followup'
    code_url = 'https://github.com/Exciton-Research/MatterWeave'
    if meta.get('code_commit'):
        code_url += '/tree/'+meta['code_commit']
    author_text = r' \and '.join(
        tex(a['name'])+r'\\'+r'\\'.join(tex(x) for x in a['affiliations'])
        for a in meta.get('authors', []) if a.get('name') and a.get('affiliations'))
    author_status = (r'\noindent\textbf{Author-review status:} Author identities, declarations or confirmations remain incomplete. This document has not been submitted.\par'
                     if pending else '')
    maximum_upper = max(r['relative_bias_percent']['high'] for r in report['windows'])
    thermal = next(r for r in report['thermal_response'] if r['side'] == 4 and r['grid'] == 'doubled')
    native = [r for r in report['native']['states'] if r['side'] == 4]
    source_fine = [r for r in report['source']['states'] if r['side'] == 4 and r['grid'] == 'doubled']
    abstract = (
        'Numerical agreement does not establish thermodynamic accuracy in an ionic-liquid model. '
        'We examine a recorded Born--Mayer--Huggins plus PPPM description of molten NaCl '
        'using 216/512-ion cells at 1083/1300 K. Thirty-two source trajectories share four '
        'seed groups across temperature, size and two mesh resolutions. '
        f'The 512-ion fine-grid density differences from a historical reference are '
        f'{central[0]["relative_bias_percent"]["mean"]:.2f} and {central[1]["relative_bias_percent"]["mean"]:.2f} percent. '
        'Both central seed intervals remain below the reference calibration band under a '
        'two-state Bonferroni construction. Four paired source-grid contrasts meet their '
        'original pointwise practical bounds. The discrepancy also persists across forty '
        'retrospective state/window combinations, whose intervals are dependent and pointwise. '
        'Sixteen native continuations provide separate implementation context; all four '
        'native density-window checks remain inconclusive. Rigid-ion density error is '
        'already established in the literature. This independent replication and resolution '
        'study quantifies a finite-window discrepancy while distinguishing numerical '
        'consistency, sampling uncertainty and physical accuracy. It does not determine '
        'equilibrium density or isolate a microscopic cause.')
    if len(abstract.split()) > 200:
        raise ValueError('Keep the draft abstract below 200 words')
    central_paragraph = (
        'The 512-ion doubled-grid source densities and their two-state adjusted intervals '
        'are listed below. Their relative discrepancies are '
        +stat(central[0]['relative_bias_percent'])+r'\% and '
        +stat(central[1]['relative_bias_percent'])
        +r'\% at 1083 and 1300 K. Both upper endpoints lie below the lower edge '
        r'of the approximately 1\% historical calibration band.')
    grid_paragraph = 'The paired doubled-minus-original density contrasts are '
    grid_paragraph += '; '.join(
        f'{8*r["side"]**3} ions, {r["target"]:g} K: {stat(r["contrast"])}'
        for r in report['source']['mesh_response'])
    grid_paragraph += r' g/cm$^3$. Each pointwise interval is within the original $\pm0.02$ g/cm$^3$ margin.'
    window_paragraph = (
        'All forty source state/window combinations and all 160 contributing seed means '
        'are retained in SI and the data. The largest upper endpoint among their pointwise '
        f'relative-density intervals is {maximum_upper:.5g}'+r'\%. '
        'Every displayed window therefore retains a negative discrepancy outside the '
        'historical calibration band. This is a sensitivity observation for the stated '
        'retrospective choices, not a simultaneous confidence statement about all windows '
        'or a demonstration that time correlation and shared preparation bias are absent.')
    thermal_paragraph = (
        'For the 512-ion doubled-grid source branches, the paired density secant is '
        +stat(thermal['slope_g_cm3_K'])+r' g cm$^{-3}$ K$^{-1}$, '
        'compared with the reference slope of -0.0005426 in the same units. '
        'The high-minus-low-temperature change in relative density discrepancy is '
        +stat(thermal['relative_bias_change_percentage_points'])
        +' percentage points. The finite-window observations thus separate an absolute '
        'density offset from the still-imprecise change in that offset across two temperatures.')
    native_paragraph = (
        'The largest native refined cell has pointwise density intervals '
        +stat(native[0]['observations']['density_g_cm3'])+' and '
        +stat(native[1]['observations']['density_g_cm3'])
        +r' g/cm$^3$ at 1083 and 1300 K. These observations have the same direction '
        'of reference discrepancy, but their different parent ages and preparations '
        'prevent a pure engine-effect inference.')
    decisions = report['original_decisions']['all']
    decision_rows = []
    for row in decisions:
        family = {'argon': 'Fluid', 'polymer': 'Melt', 'silicon': 'Si', 'salt': 'NaCl', 'salt-source': 'Source'}[row['family']]
        kind = row.get('observable', row['comparison']).replace('pressure_reduced', 'P*').replace('energy_reduced', 'U*')
        kind = kind.replace('source-density-grid', 'grid').replace('density-window', 'window').replace('pressure-bar', 'P bar')
        if row['family'] == 'polymer':
            kind = row['comparison']
        state = f'{row["target"]:g}'+(f' / s{row["side"]}' if 'side' in row else '')
        decision_rows.append((family+' '+tex(kind), state, stat(row['contrast'], 4), f'{row["margin"]:g}', row['status'].replace('_', ' ')))
    bath, structure = [], []
    for row in report['native']['states']+report['source']['states']:
        cohort = 'Source '+row['grid'] if 'grid' in row else 'Native fine'
        pressure = row['observations'].get('pressure_bar')
        if pressure is None:
            pressure = {k: row['observations']['pressure'][k]*1.6021765e6 for k in ('mean', 'low', 'high')}
        state = f'{row["target"]:g} / {row["particles"]}'
        bath.append((cohort, state, stat(row['observations']['temperature'], 4), stat(pressure, 4)))
        obs = row.get('structure', row['observations'])
        structure.append((cohort, state, stat(obs['unlike_coordination'], 4), stat(obs['crystal_order'], 4)))
    counts = Counter(r['status'] for r in decisions)
    ai = ('OpenAI Codex (GPT-6) assisted with software implementation, analysis code, '
          'literature searching and manuscript drafting to support the computational '
          'study. Reported numerical observations come from retained simulation files; '
          'figures and videos were produced programmatically from those observations. ')
    ai += ('The authors have reviewed the outputs and take responsibility for the content.'
           if meta.get('ai_disclosure_reviewed') and meta.get('references_and_scientific_claims_reviewed')
           else 'Human author verification of the outputs and this disclosure remains pending; no completed author review is asserted.')
    substitutions = dict(
        AUTHORS=author_text, AUTHOR_STATUS=author_status, ABSTRACT=abstract,
        CENTRAL_PARAGRAPH=central_paragraph,
        CENTRAL_TABLE=rows_tex((f'{r["target"]:g}', stat(r['density']), f'{r["reference_g_cm3"]:.5g}', stat(r['relative_bias_percent'])) for r in central),
        GRID_PARAGRAPH=grid_paragraph, WINDOW_PARAGRAPH=window_paragraph,
        THERMAL_PARAGRAPH=thermal_paragraph, NATIVE_PARAGRAPH=native_paragraph,
        EVIDENCE_URL=evidence_url, EVIDENCE_SHORT=evidence_commit[:7], CODE_URL=code_url,
        VERSION_STATUS=('Analysis code is pinned to revision '+meta['code_commit']+'.'
                        if meta.get('code_commit') else 'The immutable analysis-code revision is still awaiting recording in author metadata.'),
        LICENSE_STATUS=(tex('Software reuse license: '+meta['software_license']+'. Dataset reuse license: '+meta['data_license']+'.')
                        if meta.get('software_license') and meta.get('data_license')
                        else 'Software and dataset reuse licenses have not been confirmed. Public access alone does not grant reuse rights.'),
        CONTRIBUTIONS=tex(meta.get('contributions_statement') or 'Author contributions have not been supplied; author confirmation required.'),
        FUNDING=tex(meta.get('funding_statement') or 'Funding information has not been supplied; author confirmation required.'),
        CONFLICTS=tex(meta.get('conflicts_statement') or 'Competing-interest information has not been supplied; author confirmation required.'),
        AI_DISCLOSURE=tex(ai),
        PAIR_TABLE=rows_tex((f'{i}--{j}', f'{a:g}', f'{sigma:g}', f'{c:g}', f'{d:g}') for i, j, a, sigma, c, d in salt['born_pairs']),
        DECISION_TABLE=rows_tex(decision_rows),
        DECISION_COUNTS=(f'The complete original set has {counts["within_margin"]} within-margin, '
                         f'{counts["inconclusive"]} inconclusive and {counts["beyond_margin"]} beyond-margin outcomes. '
                         'The seven inconclusive outcomes are one fluid pressure, two silicon temperature and four native salt-window comparisons.'),
        BATH_TABLE=rows_tex(bath), STRUCTURE_TABLE=rows_tex(structure),
        WINDOW_TABLE=rows_tex((f'{r["particles"]} / {r["target"]} / '+('fine' if r['grid'] == 'doubled' else 'original'),
                               f'[{r["start_ps"]},{r["end_ps"]})', stat(r['observations']['density_g_cm3'], 4), stat(r['relative_bias_percent'], 4)) for r in report['windows']),
        HALF_TABLE=rows_tex((f'{8*r["side"]**3} / {r["target"]}', r['grid'], stat(r['late_minus_early'], 4)) for r in report['source_half_window']),
        GUARD_TABLE=rows_tex((f'{r["family"]}, N={r["side"]**3*(1 if r["family"] == "polymer" else 4 if r["family"] == "argon" else 8)}',
                              f'{max(v["max_force"] for v in r["matched"]):.4g}', f'{r["matched"][0]["force_limit"]:.4g}') for r in guards['parents']),
        OLD_FORCE_PARAGRAPH=(f'The original coarse-grid salt controls retain their failed force comparisons, '
                             f'with largest residual {max(r["max_force"] for r in old["matched"]):.5g} eV/\\AA. '
                             f'The separate doubled-grid short controls have largest residual '
                             f'{max(r["max_force"] for r in old_fine["matched"]):.5g} eV/\\AA. '
                             'These historical branches and the new endpoint checks remain distinct.'),
        BIBLIOGRAPHY='\n'.join(r'\bibitem{'+r['key']+'} '+tex(r['authors'])+', '+tex(r['title'])+', '
                               +tex(r['journal'])+' '+tex(r['volume'])+', '+tex(r['pages'])
                               +' ('+str(r['year'])+'). DOI: '+tex(r['doi'])+'.' for r in lit['references']
                               if r['key'] not in ('verlet', 'kg', 'sw')),
        JOURNAL=meta['target_journal'],
        SI_BIBLIOGRAPHY='\n'.join(r'\bibitem{'+r['key']+'} '+tex(r['authors'])+', '+tex(r['title'])+', '
                                  +tex(r['journal'])+' '+tex(r['volume'])+', '+tex(r['pages'])
                                  +' ('+str(r['year'])+'). DOI: '+tex(r['doi'])+'.' for r in lit['references']),
        COVER_RESULT=(f'The 512-ion fine-grid density differences are '
                      f'{central[0]["relative_bias_percent"]["mean"]:.2f}% and {central[1]["relative_bias_percent"]["mean"]:.2f}% '
                      'at the two targets. Numerical checks pass at refined resolution, '
                      'while all four native density-window checks remain inconclusive.'),
        COVER_PENDING='\n'.join('- '+item for item in pending) or '- All recorded confirmations supplied by the authors.',
        CORRESPONDING=meta.get('corresponding_author_email') or 'Not supplied')
    for stem in ('manuscript', 'supporting-information'):
        text = render(PACKAGE/(stem+'.template.tex'), substitutions)
        if meta.get('ai_disclosure_reviewed'):
            text = text.replace('Computational-assistance disclosure: draft for author review', 'Computational-assistance disclosure')
        (PACKAGE/(stem+'.tex')).write_text(text)
    (PACKAGE/'cover-letter.md').write_text(render(PACKAGE/'cover-letter.template.md', substitutions))
    claims = dict(
        analysis_sha256=report['analysis_sha256'], evidence_commit=evidence_commit,
        code_commit=meta.get('code_commit'), abstract_words=len(abstract.split()),
        central_intervals=central, largest_secondary_upper_bias_percent=maximum_upper,
        pointwise_original_grid_outcomes=dict(Counter(r['status'] for r in report['source']['decisions'])),
        original_outcomes=dict(counts), original_inconclusive=7,
        native_salt_window_outcomes=dict(Counter(r['status'] for r in report['native']['decisions'])),
        unclaimed=['First discovery of rigid-ion density error', 'Isolated microscopic cause',
                   'Established equilibrium density', 'Pure engine effect', 'Universal force-field accuracy'],
        supporting_windows=40, independent_source_groups_per_state=4, new_trajectories=0,
        publication_status='Author-review draft; not submitted', author_items_pending=pending,
        technical_integrity_is_not_author_approval=True)
    (PACKAGE/'claims.json').write_text(json.dumps(claims, indent=2)+'\n')
    print('Generated focused manuscript, SI, cover letter and claim map;', len(pending), 'author items pending.')


if __name__ == '__main__':
    generate()

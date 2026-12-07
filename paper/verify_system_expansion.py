#!/usr/bin/env python3
"""Verify the additional-system PDF against retained source and evidence."""

import hashlib
import json
from pathlib import Path
import re

import fitz

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = ROOT/'benchmarks/results/system-expansion'
    manifests = [data/'verification.json', data/'polymer-relaxation/verification.json',
        data/'water-spatial/verification.json', ROOT/'docs/media/system-expansion/verification.json']
    verified = 0
    for path in manifests:
        note = json.loads(path.read_text())
        if not note['passed']:
            raise ValueError('Evidence verification failed: '+str(path))
        for relative, sha in note['artifacts'].items():
            file = path.parent/relative
            if digest(file) != sha:
                raise ValueError('Evidence artifact changed: '+str(file))
            verified += 1
    controls = json.loads((data/'controls/results.json').read_text())
    if not controls['passed']:
        raise ValueError('Original numerical guard checks failed')
    al = json.loads((data/'aluminium.json').read_text())
    water = json.loads((data/'water.json').read_text())
    polymer = json.loads((data/'polymer-relaxation/results.json').read_text())
    spatial = json.loads((data/'water-spatial/results.json').read_text())
    later = next(s for s in polymer['states'] if s['side'] == 8 and s['target'] == 1.2)['late_minus_early']['rg2']
    expected = [f"{controls['aluminium_eos']['lattice_A']:.7f}",
        f"{controls['aluminium_eos']['bulk_modulus_GPa']:.4f}",
        f"{al['temperature_response'][-1]['high_minus_low']['pressure']['mean']*160.2176634:.5g}",
        f"{water['temperature_response'][-1]['high_minus_low']['hbonds']['mean']:.5g}",
        f"{later['mean']:.5g}"]
    pdf = ROOT/'paper/system-expansion.pdf'
    document = fitz.open(pdf)
    text = '\n'.join(page.get_text() for page in document)
    normalized = re.sub(r'[^a-z0-9.]', '', text.lower())
    for value in expected:
        if re.sub(r'[^a-z0-9.]', '', value.lower()) not in normalized:
            raise ValueError('PDF omits measured result '+value)
    if '\ufffd' in text or len(document) < 4:
        raise ValueError('PDF text extraction or layout is incomplete')
    for phrase in ('complete chain-shape equilibration is not established',
                   'not new independent', 'spatial electrostatic truncation'):
        if re.sub(r'[^a-z0-9.]', '', phrase) not in normalized:
            raise ValueError('PDF omits a material scope statement: '+phrase)
    log = (ROOT/'paper/system-expansion.log').read_text()
    if 'Overfull' in log or 'Underfull' in log:
        raise ValueError('Resolve the report layout warnings before verification')
    sources = [ROOT/'paper/generate_system_expansion.py', ROOT/'paper/system-expansion.tex',
        *manifests, data/'aluminium.json', data/'polymer.json', data/'water.json',
        data/'polymer-relaxation/results.json', data/'water-spatial/results.json',
        data/'aluminium.pdf', data/'water.pdf', data/'polymer-relaxation/relaxation.pdf']
    note = dict(passed=True, pdf_sha256=digest(pdf), pages=len(document),
        checked_artifacts=verified, measured_values_found=expected,
        independent_primary_parents=48, continued_polymer_parents=16,
        new_independent_continuation_parents=0, spatial_branches=len(spatial['runs']),
        layout_warnings=False, retained_material_limitations=True,
        inputs={str(p.relative_to(ROOT)):digest(p) for p in sources},
        scope='Exploratory scientific study report with author/affiliation placeholders, not submitted or accepted. Checks identify evidence and measured values; they are not peer review.')
    (ROOT/'paper/system-expansion-verification.json').write_text(json.dumps(note, indent=2)+'\n')
    print(json.dumps({k:v for k,v in note.items() if k != 'inputs'}, indent=2))


if __name__ == '__main__':
    main()

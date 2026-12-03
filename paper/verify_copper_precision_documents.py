#!/usr/bin/env python3
"""Bind compiled precision papers to verified results and unchanged runtime."""

import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re

import fitz

from benchmarks.publish_copper_precision import artifacts,read
from benchmarks.research_followup import digest,write_json
from paper.verify_documents import test_receipt,verify_full_matrices

ROOT=Path(__file__).resolve().parents[1]


def inspect(folder,stem,allow_synthetic=False):
    pdf=folder/(stem+'.pdf'); source=folder/(stem+'.tex'); log=folder/(stem+'.log')
    bib=folder/(stem+'.blg'); text=log.read_text(errors='replace')
    if (re.search(r'(?:Reference|Citation).*undefined|undefined references',text)
            or 'Overfull \\' in text or not bib.is_file() or 'Warning--' in bib.read_text()):
        raise ValueError('Unresolved bibliography/reference/layout diagnostics: '+stem)
    with fitz.open(pdf) as document:
        fonts={f[0]:f for page in document for f in page.get_fonts(full=True)}
        for xref,font in fonts.items():
            if not (document.extract_font(xref)[3] or font[2]=='Type3' and '/CharProcs' in document.xref_object(xref)):
                raise ValueError('Unembedded PDF font: '+stem)
        contents='\n'.join(page.get_text() for page in document)
        if not allow_synthetic and 'SYNTHETIC' in contents: raise ValueError('Test data cannot become a production paper')
        result=dict(pages=len(document),words=len(contents.split()),embedded_fonts=len(fonts),pdf_sha256=digest(pdf))
    return dict(result,source_sha256=digest(source),log_sha256=digest(log),bibtex_log_sha256=digest(bib),
        undefined_references=False,bibtex_warnings=False,overfull_boxes=False)


def verify(folder,main,native,docs_report,test314,test310,media):
    generated=read(folder/'copper-precision-evidence.json')
    if generated['program_sha256']!=digest(ROOT/'paper/generate_copper_precision.py'):
        raise ValueError('Outcome generator changed')
    for name,sha in generated['outputs'].items():
        if digest(folder/name)!=sha: raise ValueError('Generated result changed: '+name)
    for name,sha in generated['input_sha256'].items():
        if digest(ROOT/name)!=sha: raise ValueError('Generated input changed: '+name)
    evidence={}
    for kind,base in (('main',main),('native',native)):
        proof=read(base/'publication-verification.json'); stamp=read(base/'evidence.json')
        if not proof['passed'] or proof['evidence_sha256']!=digest(base/'evidence.json') or stamp['artifacts']!=artifacts(base):
            raise ValueError('Complete publication integrity required')
        raw=read(base/'raw-verification.json.gz')
        expected=1264 if kind=='main' else 27
        if raw['independent_statistics']['intervals_checked']!=expected or not raw['passed']:
            raise ValueError('Complete independent interval verification required')
        evidence[kind]=dict(publication_verification_sha256=digest(base/'publication-verification.json'),
            independent_raw_verification_sha256=digest(base/'raw-verification.json.gz'),
            independent_intervals=expected,full_raw_public=False)
    historical=ROOT/'benchmarks/results/copper-path-validation'; runtime=read(historical/'validation.json')
    current={p.name:digest(p) for p in sorted((ROOT/'matterweave').glob('*.py'))}
    if current!=runtime['runtime_sha256']: raise ValueError('Historical full matrices do not cover this runtime')
    full=verify_full_matrices(historical)
    tests={version:test_receipt(path) for version,path in (('3.14',test314),('3.10',test310))}
    if any(t['tests']<20 or t['skips'] for t in tests.values()): raise ValueError('Complete precision test runs required')
    docs=read(docs_report)
    if not docs.get('examples') or any(not r.get('passed') for r in docs['examples']):
        raise ValueError('Complete documented example validation required')
    movies=read(media/'verification.json')
    if not movies['passed'] or movies['manifest_sha256']!=digest(media/'manifest.json'):
        raise ValueError('Verified recorded-coordinate media required')
    shared=dict(date=datetime.now(timezone.utc).date().isoformat(),passed=True,verifier_sha256=digest(__file__),
        precision_results=evidence,generated_evidence_sha256=digest(folder/'copper-precision-evidence.json'),
        docs=dict(report_sha256=digest(docs_report),**docs),research_tests=tests,unchanged_runtime_full_matrices=full,
        media_verification_sha256=digest(media/'verification.json'),author_metadata='pending',
        scope='Document, evidence and numerical integrity; no guarantee of canonical sampling, calibrated coverage, '
        'thermodynamic-limit convergence, unique microscopic attribution or experimental agreement.')
    for stem,template in (('copper-elasticity','copper-precision-article'),('copper-confirmation-si','copper-precision-si')):
        if (folder/(stem+'.tex')).read_bytes()!=(ROOT/'paper/templates'/(template+'.tex')).read_bytes():
            raise ValueError('Rendered manuscript differs from its reviewed outcome-bound template')
        write_json(folder/(stem+'-verification.json'),dict(shared,document=inspect(folder,stem)))
    return shared


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper',type=Path,default=ROOT/'paper')
    for name in ('main','native','docs-report','test314','test310','media'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    result=verify(a.paper.resolve(),a.main.resolve(),a.native.resolve(),a.docs_report.resolve(),
        a.test314.resolve(),a.test310.resolve(),a.media.resolve())
    print(json.dumps({k:v for k,v in result.items() if k!='unchanged_runtime_full_matrices'},indent=2))

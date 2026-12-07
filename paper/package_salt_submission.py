#!/usr/bin/env python3
"""Create a portable journal-source bundle without submitting or sending it."""

import json
from pathlib import Path
import zipfile

from generate_salt_submission import DATA, PACKAGE, ROOT, load, sha


def package():
    receipt = load(PACKAGE/'readiness.json')
    if not receipt['technical_integrity_passed']:
        raise ValueError('Verify the PDFs before packaging')
    for relative, expected in receipt['artifacts'].items():
        if sha(ROOT/relative) != expected:
            raise ValueError('Reverify changed artifact: '+relative)
    entries = {}
    for stem in ('manuscript', 'supporting-information'):
        text = (PACKAGE/(stem+'.tex')).read_text().replace('../../benchmarks/results/salt-submission/', 'figures/')
        entries[stem+'.tex'] = text.encode('ascii')
        entries[stem+'.pdf'] = (PACKAGE/(stem+'.pdf')).read_bytes()
    for name in ('density', 'windows', 'traces'):
        for suffix in ('.pdf', '.png'):
            entries['figures/'+name+suffix] = (DATA/(name+suffix)).read_bytes()
    for name in ('cover-letter.md', 'claims.json', 'readiness.json'):
        entries[name] = (PACKAGE/name).read_bytes()
    entries['README.txt'] = (
        'Portable source bundle for author review. No manuscript has been submitted.\n'
        'Read readiness.json and resolve every author item before journal upload.\n'
        'From this directory, compile with:\n'
        '  tectonic manuscript.tex\n'
        '  tectonic supporting-information.tex\n'
        'The figures are recorded-data plots, not generative images.\n'
        'Raw evidence and exact code revisions are cited in the manuscripts.\n').encode('ascii')
    import hashlib
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in entries.items()}
    entries['provenance.json'] = (json.dumps(dict(artifacts=hashes, evidence_commit=load(DATA/'results.json')['protocol']['evidence_commit'],
                                                 author_approved=receipt['ready_for_submission']), indent=2)+'\n').encode('ascii')
    destination = PACKAGE/'submission-source.zip'
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in sorted(entries.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 7, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
    record = dict(passed=True, zip_sha256=sha(destination), members=len(entries),
                  ready_for_submission=receipt['ready_for_submission'], sent=False,
                  scope='Portable source and figure packaging only. This program never sends or submits a manuscript.')
    (PACKAGE/'package-verification.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    package()

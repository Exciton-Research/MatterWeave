#!/usr/bin/env python3
"""Verify a recorded runtime against current source or an explicit Git snapshot."""

import hashlib
import json
from pathlib import Path
import re
import subprocess


ROOT=Path(__file__).resolve().parents[1]


def verify_runtime(hashes,*,historical=False,commit=None):
    if commit is None:commit=json.loads((ROOT/'benchmarks/results/reference-throughput/validation.json').read_text())['runtime_commits']['optimized']
    if not re.fullmatch('[0-9a-f]{40}',commit):raise ValueError('historical runtime requires a complete recorded commit')
    if not historical and set(hashes)!={path.name for path in (ROOT/'matterweave').glob('*.py')}:
        raise ValueError('runtime inventory differs from the frozen evidence; use --historical-snapshot for its recorded commit')
    for name,digest in hashes.items():
        if not re.fullmatch(r'[A-Za-z0-9_]+\.py',name):raise ValueError('invalid runtime module name')
        data=subprocess.check_output(['git','show',commit+':matterweave/'+name],cwd=ROOT) if historical else (ROOT/'matterweave'/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('runtime differs from the evidence snapshot: '+name)
    return commit if historical else 'current source'

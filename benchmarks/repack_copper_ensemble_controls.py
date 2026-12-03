#!/usr/bin/env python3
"""Losslessly compress the eight archived control trajectories and reverify."""

import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path

from benchmarks.publish_copper_ensemble import check_artifacts, verify
from benchmarks.research_followup import digest, write_json


def check_adjustment(data):
    evidence = json.loads((data/'evidence.json').read_text())
    stage = evidence['control_storage_adjustment']
    if stage['program_sha256'] != digest(__file__):
        raise ValueError('Control-storage program changed')
    history = data/'storage-history'
    original_path = history/'evidence-before-control-gzip.json'
    verification_path = history/'verification-before-control-gzip.json'
    if (digest(original_path) != stage['previous_evidence_sha256'] or
            digest(verification_path) != stage['previous_verification_sha256']):
        raise ValueError('Original publication receipts changed')
    original = json.loads(original_path.read_text())
    previous = json.loads(verification_path.read_text())
    if not previous['passed'] or previous['evidence_sha256'] != digest(original_path):
        raise ValueError('Original publication was not verified')
    compared = deepcopy(evidence)
    compared.pop('control_storage_adjustment')
    expected = deepcopy(original)
    if len(stage['changes']) != 8:
        raise ValueError('All eight implementation-control trajectories are required')
    for row in stage['changes']:
        relative = row['original_path']; stored = row['stored_path']
        if (not relative.endswith('/lammps/dump') or stored != relative+'.gz' or
                row['original_sha256'] != original['gate_artifacts'][relative]):
            raise ValueError('Control trajectory identity changed')
        path = data/'implementation-gates'/stored
        if (digest(path) != row['stored_sha256'] or
                hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() != row['original_sha256'] or
                (data/'implementation-gates'/relative).exists()):
            raise ValueError('Lossless trajectory storage differs')
        expected['gate_storage'][relative] = stored
    if compared != expected:
        raise ValueError('Compression changed another observation or definition')
    return dict(passed=True, trajectories=8, program_sha256=digest(__file__),
        previous_evidence_sha256=digest(original_path),
        previous_verification_sha256=digest(verification_path),
        scope='Additional lossless control-trajectory compression only. Original publication receipts and all original observation digests are preserved.')


def repack(data, workers):
    evidence_path = data/'evidence.json'
    evidence = json.loads(evidence_path.read_text())
    previous = json.loads((data/'verification.json').read_text())
    if (not previous['passed'] or previous['evidence_sha256'] != digest(evidence_path) or
            'control_storage_adjustment' in evidence):
        raise ValueError('A verified archive without a previous adjustment is required')
    check_artifacts(data, evidence['artifacts'], evidence['storage'])
    gates = data/'implementation-gates'
    check_artifacts(gates, evidence['gate_artifacts'], evidence['gate_storage'])
    names = sorted(name for name in evidence['gate_artifacts'] if name.endswith('/lammps/dump'))
    if len(names) != 8 or any(name in evidence['gate_storage'] for name in names):
        raise ValueError('Expected eight original uncompressed control trajectories')
    history = data/'storage-history'; history.mkdir(exist_ok=False)
    (history/'evidence-before-control-gzip.json').write_bytes(evidence_path.read_bytes())
    (history/'verification-before-control-gzip.json').write_bytes((data/'verification.json').read_bytes())
    changes = []
    for name in names:
        original = gates/name; payload = original.read_bytes()
        stored = original.with_name(original.name+'.gz')
        with stored.open('xb') as stream:
            stream.write(gzip.compress(payload, mtime=0))
        if (gzip.decompress(stored.read_bytes()) != payload or
                hashlib.sha256(payload).hexdigest() != evidence['gate_artifacts'][name]):
            raise ValueError('Compressed trajectory does not preserve its original bytes')
        changes.append(dict(original_path=name, stored_path=name+'.gz',
            original_sha256=evidence['gate_artifacts'][name], stored_sha256=digest(stored)))
        evidence['gate_storage'][name] = name+'.gz'
    evidence['control_storage_adjustment'] = dict(program_sha256=digest(__file__),
        previous_evidence_sha256=digest(history/'evidence-before-control-gzip.json'),
        previous_verification_sha256=digest(history/'verification-before-control-gzip.json'),
        changes=changes)
    write_json(evidence_path, evidence)
    for name in names:
        (gates/name).unlink()
    check_adjustment(data)
    result = verify(data, workers)
    if not result['passed']:
        raise ValueError('Reanalysis after lossless compression failed')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    repack(args.data.resolve(), args.workers)
    print('Losslessly compressed eight control trajectories and reverified all 224 pairs, 5184 configurations and 960 source evaluations.')

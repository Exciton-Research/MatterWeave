#!/usr/bin/env python3
"""Publish and reanalyze the diagnostic copper studies without replacing history."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from benchmarks.research_followup import digest, write_json

ROOT = Path(__file__).resolve().parents[1]


def artifacts(folder):
    return {str(path.relative_to(folder)): digest(path) for path in sorted(folder.rglob('*'))
        if path.is_file() and path.relative_to(folder).as_posix() not in ('evidence.json', 'verification.json')}


def check_files(folder, entries):
    for name, expected in entries.items():
        if digest(folder/name) != expected:
            raise ValueError('published bytes differ: '+str(folder/name))


def verify(folder, recompute=True, workers=2):
    evidence = json.loads((folder/'evidence.json').read_text())
    if evidence['publisher_sha256'] != digest(__file__) or artifacts(folder) != evidence['artifacts']:
        raise ValueError('published artifacts or verifier changed')
    check_files(ROOT, evidence['helpers_sha256'])
    report = json.loads((folder/'analysis.json').read_text()); originals = 0
    if evidence['kind'] == 'sampling':
        from benchmarks import copper_sampling as study
        from benchmarks.copper_sampling_analysis import analyze, verify_registration
        _, p = verify_registration(folder)
        for case in study.cases(p):
            raw = folder/case['engine']/case['name']; receipt = study.verify_case(raw)
            if receipt['case'] != case or not receipt['passed']:
                raise ValueError('published parent identity differs')
            for name, expected in receipt['original_compressed_sha256'].items():
                if hashlib.sha256(gzip.decompress((raw/(name+'.gz')).read_bytes())).hexdigest() != expected:
                    raise ValueError('original decompressed observations differ')
                originals += 1
        if len(list(folder.glob('*/*/complete.json'))) != 152:
            raise ValueError('all native and source receipts required')
        for path in (folder/'implementation-gates').rglob('*.gz'):
            # Gzip stream integrity is checked even for controls not selected as
            # inference data. Their complete original files remain in the archive.
            gzip.decompress(path.read_bytes())
        reanalysis_data = folder
    else:
        from benchmarks.copper_mechanism import analyze
        reanalysis_data = ROOT/'benchmarks/results/copper-ensemble'
        for path in (folder/'cases').glob('*.gz'):
            row = json.loads(gzip.decompress(path.read_bytes())); check_files(ROOT, row['inputs'])
        if len(list((folder/'cases').glob('*.gz'))) != 64:
            raise ValueError('all original mechanism parents required')
    if recompute:
        with TemporaryDirectory(prefix='copper-'+evidence['kind']+'-reanalysis-') as temporary:
            repeated = analyze(reanalysis_data, Path(temporary), workers=workers)
            if repeated != report:
                raise ValueError('published archive reanalysis differs')
    return dict(passed=True, kind=evidence['kind'], complete_reanalysis=recompute,
        artifacts=len(evidence['artifacts']), original_compressed_files_verified=originals,
        evidence_sha256=digest(folder/'evidence.json'), analysis_sha256=digest(folder/'analysis.json'),
        verifier_sha256=digest(__file__), scope=report['scope'])


def publish(data, analysis, out, kind, gates=None, workers=2):
    if out.exists():
        raise ValueError('publish into a fresh directory')
    report = json.loads((analysis/'analysis.json').read_text())
    out.mkdir(parents=True)
    helpers = ['benchmarks/publish_copper_sampling.py', 'benchmarks/copper_mechanism.py',
        'benchmarks/copper_ensemble_curvature.py', 'benchmarks/copper_ensemble_statistics.py',
        'benchmarks/copper_confirmation_analysis.py', 'benchmarks/protocols/copper-sampling-analysis-protocol.json']
    shutil.copy2(analysis/'analysis.json', out/'analysis.json'); shutil.copytree(analysis/'cases', out/'cases')
    if kind == 'sampling':
        if gates is None:
            raise ValueError('retain the complete implementation gates')
        collection = json.loads((data/'collection.json').read_text())
        if collection['completed'] != 152 or collection['failures']:
            raise ValueError('all registered trajectories must complete')
        for name in ('environment.json', 'collection.json'):
            shutil.copy2(data/name, out/name)
        for engine in ('native', 'lammps'):
            shutil.copytree(data/engine, out/engine)
        shutil.copytree(gates, out/'implementation-gates')
        helpers.extend(['benchmarks/copper_sampling.py', 'benchmarks/copper_sampling_analysis.py',
            'benchmarks/copper_stress_conventions.py', 'benchmarks/protocols/copper-sampling-protocol.json'])
        if report['configurations_checked'] != 5832:
            raise ValueError('complete configuration checks required')
    elif kind != 'mechanism' or report['primary_configurations'] != 3072:
        raise ValueError('registered analysis kind or configuration count differs')
    for protocol in ('copper-sampling-protocol.json', 'copper-sampling-analysis-protocol.json'):
        shutil.copy2((ROOT/'benchmarks/protocols')/protocol, out/protocol)
    (out/'README.md').write_text('# Copper '+kind+' evidence\n\n'+report['scope']+'\n\n'
        'Original histories remain under `../copper-ensemble`. No independent NPT parents are added. '
        'The protocols, per-parent analyses and all failed statistical diagnostics are retained. '
        'Use `python -m benchmarks.publish_copper_sampling verify --out '+str(out.relative_to(ROOT))+
        '` for complete reanalysis from the published observations.\n', encoding='ascii')
    evidence = dict(kind=kind, artifacts=artifacts(out), publisher_sha256=digest(__file__),
        helpers_sha256={name: digest(ROOT/name) for name in helpers}, source_analysis_sha256=digest(analysis/'analysis.json'))
    write_json(out/'evidence.json', evidence)
    result = verify(out, workers=workers); write_json(out/'verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('publish', 'verify')); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path); parser.add_argument('--analysis', type=Path)
    parser.add_argument('--kind', choices=('sampling', 'mechanism')); parser.add_argument('--gates', type=Path)
    parser.add_argument('--workers', type=int, default=2); args = parser.parse_args()
    if args.action == 'verify':
        print(json.dumps(verify(args.out.resolve(), workers=args.workers), indent=2))
    else:
        if args.analysis is None or args.kind is None:
            parser.error('--analysis and --kind are required for publishing')
        publish(args.data, args.analysis.resolve(), args.out.resolve(), args.kind, args.gates, args.workers)

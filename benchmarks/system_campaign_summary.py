"""Publish compact system-campaign observations while retaining first failures."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish(initial_path, followup_path, out):
    initial = json.loads(initial_path.read_text())
    followup = json.loads(followup_path.read_text()) if followup_path else None
    passes = [initial] + ([followup] if followup else [])
    if any(not report['sources_unchanged'] for report in passes):
        raise ValueError('A campaign input or runtime changed during execution')
    rows = {row['input']:row for row in initial['cases']}
    if followup:
        if {k:v for k,v in initial['parameters'].items() if k != 'workers'} != {
                k:v for k,v in followup['parameters'].items() if k != 'workers'}:
            raise ValueError('Follow-up settings differ from the initial campaign')
        for row in followup['cases']:
            if row['input'] not in rows or rows[row['input']]['passed']:
                raise ValueError('Follow-up must identify an original failed configuration')
            rows[row['input']] = row
    for report in passes:
        for name, checksum in report['runtime_sha256'].items():
            if digest(ROOT/'matterweave'/name) != checksum:
                raise ValueError('Runtime differs from campaign: '+name)
    for row in rows.values():
        if digest(ROOT/row['input']) != row['input_sha256']:
            raise ValueError('Input differs from its final observation: '+row['input'])
        for name, checksum in row.get('imported_files', {}).items():
            if digest(ROOT/name) != checksum:
                raise ValueError('Imported input differs: '+name)
        if row['passed']:
            checks = row['checks']
            prefix, extra = row['prefix_steps'], row['continuation_steps']
            if (checks['numpy']['last_step'] != prefix or
                    checks['uninterrupted']['last_step'] != prefix+extra or
                    checks['resumed']['first_step'] != prefix or
                    checks['resumed']['last_step'] != prefix+extra):
                raise ValueError('Completed step range differs from the intended range')
    cases = sorted(rows.values(), key=lambda row:row['input'])
    report = dict(scope=initial['scope'], parameters=initial['parameters'],
        python=initial['python'], numpy=initial['numpy'], platform=initial['platform'],
        engine_commit_at_execution=initial['engine_commit'], runtime_sha256=initial['runtime_sha256'],
        total=len(cases), passed=sum(row['passed'] for row in cases),
        failed=sum(not row['passed'] for row in cases),
        python_backend_cases=sum(row['checks'].get('python', {}).get('status') == 'passed' for row in cases),
        python_backend_not_applicable=sum(row['checks'].get('python', {}).get('status') == 'not_applicable' for row in cases),
        particle_counts=sorted({row['particles'] for row in cases if 'particles' in row}),
        distinct_top_level_model_classes=len({name for row in cases for name in row.get('models', [])}),
        first_pass=dict(total=initial['total'], passed=initial['passed'], failed=initial['failed'],
            report_sha256=digest(initial_path), runner_sha256=initial['runner_sha256'],
            original_failures=[row for row in initial['cases'] if not row['passed']]),
        followup=None if not followup else dict(total=followup['total'], passed=followup['passed'],
            failed=followup['failed'], report_sha256=digest(followup_path),
            parameters=followup['parameters'],
            runner_sha256=followup['runner_sha256'], thread_environment=followup['thread_environment']),
        cases=cases)
    # Published commands use stable placeholders; per-case raw commands are retained locally.
    encoded = json.dumps(report, indent=2)
    workspace = ROOT.parent.parent
    for old, replacement in ((str(initial_path.parent), '<initial-raw>'),
                             (str(followup_path.parent) if followup_path else '<absent>', '<followup-raw>'),
                             (str(ROOT), '<engine>'), (str(workspace), '<workspace>')):
        encoded = encoded.replace(old, replacement)
    out.mkdir(parents=True, exist_ok=False)
    (out/'results.json').write_text(encoded+'\n')
    with (out/'cases.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('input','particles','models','python','numpy','checkpoint_state',
                         'continuation_observations','backend_max_absolute_difference','passed'))
        for row in cases:
            checks = row['checks']
            writer.writerow((row['input'], row.get('particles'), ';'.join(row.get('models', [])),
                checks.get('python', {}).get('status'), checks.get('numpy', {}).get('status'),
                checks.get('checkpoint_state', {}).get('passed'),
                checks.get('continuation_observations', {}).get('passed'),
                checks.get('backend_observations', {}).get('maximum_absolute_difference'), row['passed']))
    print(json.dumps({key:report[key] for key in ('total','passed','failed',
        'python_backend_cases','python_backend_not_applicable','distinct_top_level_model_classes')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--followup', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    publish(args.initial.resolve(), args.followup.resolve() if args.followup else None, args.out.resolve())


if __name__ == '__main__':
    main()

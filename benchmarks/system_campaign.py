"""Exercise bundled systems through the public CLI and compare continuations.

Run from the engine checkout with NumPy installed. Every example JSON is
included. Raw outputs are retained separately from the concise report.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observations(text):
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows or 'step' not in rows[0]:
        raise ValueError('Missing completed-step CSV observations')
    values = []
    for row in rows:
        current = {}
        for key, value in row.items():
            if key in ('stage',) or value is None:
                continue
            number = float(value)
            if not math.isfinite(number):
                raise ValueError('Nonfinite observation in '+str(key))
            current[key] = number
        values.append(current)
    return values


def execute(command, directory, label, timeout):
    started = time.monotonic()
    try:
        process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                 timeout=timeout)
        stdout, stderr, code = process.stdout, process.stderr, process.returncode
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout or b''
        stderr = error.stderr or b''
        stdout = stdout.decode(errors='replace') if isinstance(stdout, bytes) else stdout
        stderr = stderr.decode(errors='replace') if isinstance(stderr, bytes) else stderr
        code = None
    (directory/(label+'.csv')).write_text(stdout)
    (directory/(label+'.stderr')).write_text(stderr)
    result = dict(command=command, exit_code=code, seconds=time.monotonic()-started,
                  stdout_sha256=digest(directory/(label+'.csv')),
                  stderr_sha256=digest(directory/(label+'.stderr')))
    if code != 0:
        result.update(status='timeout' if code is None else 'execution_failed',
                      detail=stderr[-2000:])
        return result, None
    try:
        rows = observations(stdout)
    except (ValueError, TypeError) as error:
        result.update(status='invalid_observations', detail=str(error))
        return result, None
    result.update(status='passed', frames=len(rows), first_step=rows[0]['step'],
                  last_step=rows[-1]['step'])
    return result, rows


def checkpoint_comparison(first, second):
    with np.load(first, allow_pickle=False) as left, np.load(second, allow_pickle=False) as right:
        if set(left.files) != set(right.files):
            return dict(passed=False, reason='Checkpoint field inventories differ')
        differences = []
        for key in left.files:
            a, b = left[key], right[key]
            equal = (json.loads(str(a)) == json.loads(str(b))) if key == 'metadata' else (
                a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes())
            if not equal:
                differences.append(key)
        return dict(passed=not differences, fields=len(left.files), differing_fields=differences)


def numeric_comparison(left, right, rtol, atol):
    if len(left) != len(right) or any(set(a) != set(b) for a, b in zip(left, right)):
        return dict(passed=False, reason='Observation grids or columns differ')
    worst = 0.0
    maximum = 0.0
    for a, b in zip(left, right):
        for key in a:
            difference = abs(a[key]-b[key])
            maximum = max(maximum, difference)
            worst = max(worst, difference/(atol+rtol*max(abs(a[key]), abs(b[key]))))
    return dict(passed=worst <= 1, maximum_absolute_difference=maximum,
                maximum_tolerance_ratio=worst)


def run_case(source, out, steps, continuation, timeout, rtol, atol):
    from matterweave.runfile import read_run
    from matterweave.protocol import parse_stages
    relative = source.relative_to(ROOT).as_posix()
    directory = out/source.relative_to(ROOT/'examples').with_suffix('')
    directory.mkdir(parents=True, exist_ok=False)
    result = dict(input=relative, input_sha256=digest(source), checks={})
    try:
        run = read_run(source)
        result.update(particles=len(run.state.positions), dt=run.dt,
                      models=[type(model).__name__ for model in run.potentials],
                      imported_files={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p.resolve()):digest(p)
                                      for p in run.source_paths},
                      numpy_required=bool(run.npt or run.nvt or run.protocol or run.integrator))
        prefix, extra = steps, continuation
        if run.protocol:
            total = sum(stage.steps for _, stage in parse_stages(run.protocol))
            prefix = min(steps, max(1, total-continuation))
            extra = min(continuation, total-prefix)
        result.update(prefix_steps=prefix, continuation_steps=extra)
        base = [sys.executable, '-m', 'matterweave']
        common = ['--input', str(source), '--pressure']
        short = directory/'prefix.npz'
        long = directory/'uninterrupted.npz'
        resumed = directory/'resumed.npz'
        check, rows = execute(base+common+['--backend','numpy','--steps',str(prefix),
                              '--checkpoint',str(short)], directory, 'numpy', timeout)
        result['checks']['numpy'] = check
        if not result['numpy_required']:
            reference, reference_rows = execute(base+common+['--backend','python','--steps',str(prefix)],
                                                directory, 'python', timeout)
            result['checks']['python'] = reference
            if rows is not None and reference_rows is not None:
                result['checks']['backend_observations'] = numeric_comparison(rows, reference_rows, rtol, atol)
        else:
            result['checks']['python'] = dict(status='not_applicable',
                reason='This input uses array-only ensemble, integrator or protocol settings')
        if rows is not None:
            original = digest(short)
            long_result, long_rows = execute(base+common+['--backend','numpy','--steps',str(prefix+extra),
                                               '--checkpoint',str(long)], directory, 'uninterrupted', timeout)
            resume_result, resume_rows = execute(base+['--resume',str(short),'--steps',str(extra),
                                      '--pressure','--checkpoint',str(resumed)], directory, 'resumed', timeout)
            result['checks']['uninterrupted'] = long_result
            result['checks']['resumed'] = resume_result
            result['checks']['source_checkpoint_preserved'] = dict(passed=digest(short) == original)
            if long_rows is not None and resume_rows is not None:
                result['checks']['checkpoint_state'] = checkpoint_comparison(long, resumed)
                result['checks']['continuation_observations'] = numeric_comparison(
                    [row for row in long_rows if row['step'] >= check['last_step']], resume_rows, rtol, atol)
        failures = [name for name, value in result['checks'].items() if value.get('passed') is False or
                    value.get('status') not in (None, 'passed', 'not_applicable')]
        result.update(passed=not failures, failed_checks=failures)
    except Exception as error:
        result.update(passed=False, error=type(error).__name__+': '+str(error))
    (directory/'case.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--continuation', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--timeout', type=float, default=90)
    parser.add_argument('--rtol', type=float, default=1e-8)
    parser.add_argument('--atol', type=float, default=1e-10)
    parser.add_argument('--inputs', nargs='+', type=Path,
                        help='Selected example JSON paths for an explicitly recorded follow-up')
    args = parser.parse_args()
    if min(args.steps, args.continuation, args.workers, args.timeout, args.rtol, args.atol) <= 0:
        parser.error('counts, deadlines and tolerances must be positive')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cases = sorted(p.resolve() for p in args.inputs) if args.inputs else sorted((ROOT/'examples').rglob('*.json'))
    if any(not p.is_relative_to(ROOT/'examples') or p.suffix != '.json' for p in cases):
        parser.error('inputs must be JSON files inside the engine examples directory')
    sources = {str(p.relative_to(ROOT)):digest(p) for p in cases}
    runtime = {p.name:digest(p) for p in sorted((ROOT/'matterweave').glob('*.py'))}
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(run_case, p, out, args.steps, args.continuation,
                            args.timeout, args.rtol, args.atol) for p in cases]
        for task in as_completed(tasks):
            result = task.result()
            results.append(result)
            print(json.dumps(dict(completed=len(results), input=result['input'],
                                  passed=result['passed'], failures=result.get('failed_checks'),
                                  error=result.get('error'))), flush=True)
    unchanged = all(digest(ROOT/name) == checksum for name, checksum in sources.items())
    unchanged = unchanged and all(digest(ROOT/'matterweave'/name) == checksum for name, checksum in runtime.items())
    report = dict(scope='Short bundled-system execution, backend observations and same-environment checkpoint continuation; not physical validation or equilibration.',
                  python=sys.version, numpy=np.__version__, platform=platform.platform(),
                  engine_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  runner_sha256=digest(__file__), runtime_sha256=runtime, input_sha256=sources,
                  parameters=dict(steps=args.steps, continuation=args.continuation, workers=args.workers,
                                  timeout_seconds=args.timeout, rtol=args.rtol, atol=args.atol),
                  thread_environment={key:os.environ.get(key) for key in
                                      ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','PYTHONHASHSEED')},
                  sources_unchanged=unchanged, total=len(results),
                  passed=sum(r['passed'] for r in results), failed=sum(not r['passed'] for r in results),
                  cases=sorted(results, key=lambda r:r['input']))
    (out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    if not unchanged or report['failed']:
        raise SystemExit('Failures retained in results.json and per-case files')


if __name__ == '__main__':
    main()

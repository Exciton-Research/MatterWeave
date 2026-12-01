#!/usr/bin/env python3
"""Run every test module with a deadline and retain failures and timeouts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def run_module(module, cwd, out, timeout):
    start = time.monotonic()
    log = out/(module + '.log')
    command = [sys.executable, *(['-S'] if sys.flags.no_site else []), '-m', 'unittest', '-v', module]
    with log.open('w', encoding='utf-8') as stream:
        # A new process group lets a deadline terminate child CLI processes too.
        process = subprocess.Popen(command, cwd=cwd, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=os.name != 'nt')
        try:
            code = process.wait(timeout=timeout)
            status = 'passed' if code == 0 else 'failed'
        except subprocess.TimeoutExpired:
            if os.name == 'nt':
                process.kill()
            else:
                import signal
                try:os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:pass
            process.wait()
            code, status = process.returncode, 'timeout'
    data = log.read_text(errors='replace')
    counts = re.findall(r'Ran (\d+) tests? in', data)
    skipped = re.findall(r'^OK \(skipped=(\d+)\)$', data, re.M)
    if status == 'passed' and (not counts or not re.search(r'^OK(?: \(skipped=\d+\))?$', data, re.M)):
        status = 'incomplete'
    return dict(module=module, command=command, status=status, exit_code=code,
                elapsed_seconds=time.monotonic()-start, tests=int(counts[-1]) if counts else None,
                skips=int(skipped[-1]) if skipped else 0, log=log.name,
                log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=180.)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--cwd', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.timeout <= 0 or args.workers <= 0:
        parser.error('timeout and workers must be positive')
    cwd, out = args.cwd.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    modules = sorted('tests.'+p.stem for p in (cwd/'tests').glob('test_*.py'))
    if not modules:
        raise ValueError('no test modules discovered')
    runner_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    test_digests = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((cwd/'tests').glob('*.py'))}
    probe = subprocess.check_output([sys.executable,*(['-S'] if sys.flags.no_site else []),'-c',
        'import pathlib,matterweave; print(pathlib.Path(matterweave.__file__).resolve().parent)'],cwd=cwd,text=True)
    runtime = Path(probe.strip())
    runtime_digests = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(runtime.glob('*.py'))}
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_module, module, cwd, out, args.timeout) for module in modules]
        for future in as_completed(futures):
            row = future.result(); results.append(row)
            print(json.dumps(dict(module=row['module'], status=row['status'], tests=row['tests'])), flush=True)
    report = dict(passed=all(r['status'] == 'passed' for r in results), python=sys.version,
                  modules=len(modules), completed_tests=sum(r['tests'] or 0 for r in results),
                  skips=sum(r['skips'] for r in results), timeout_seconds=args.timeout,
                  workers=args.workers, cases=sorted(results, key=lambda r: r['module']),
                  runtime_directory=str(runtime), runtime_sha256=runtime_digests,
                  test_sha256=test_digests, runner_sha256=runner_digest)
    if any(hashlib.sha256((runtime/name).read_bytes()).hexdigest()!=value for name,value in runtime_digests.items()):
        raise ValueError('runtime changed during the test matrix')
    if any(hashlib.sha256((cwd/'tests'/name).read_bytes()).hexdigest()!=value for name,value in test_digests.items()):
        raise ValueError('tests changed during the test matrix')
    (out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    if not report['passed']:
        raise SystemExit('Failures or timeouts retained; inspect every module record.')


if __name__ == '__main__':
    main()

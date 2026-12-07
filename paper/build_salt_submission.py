#!/usr/bin/env python3
"""Build and check the author-review package locally; never submit it."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tectonic', default='tectonic')
    parser.add_argument('--require-ready', action='store_true')
    parser.add_argument('--skip-analysis', action='store_true', help='Use already verified derived observations')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    commands = []
    if not args.skip_analysis:
        commands.append([sys.executable, '-m', 'benchmarks.analyze_salt_submission'])
    commands.append([sys.executable, 'paper/generate_salt_submission.py'])
    for stem in ('manuscript', 'supporting-information'):
        commands.append([args.tectonic, '-X', 'compile', '--keep-logs', 'paper/submission/'+stem+'.tex'])
    commands.append([sys.executable, 'paper/verify_salt_submission.py']+(['--require-ready'] if args.require_ready else []))
    commands.append([sys.executable, 'paper/package_salt_submission.py'])
    for command in commands:
        subprocess.run(command, cwd=root, check=True)
    print('Built paper/submission/submission-source.zip. No files were sent or submitted.')


if __name__ == '__main__':
    main()

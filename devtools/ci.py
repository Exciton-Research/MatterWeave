#!/usr/bin/env python3
"""Portable package validation used by local checks and hosted CI."""

import argparse
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def run(arguments, *, cwd=ROOT, log=None):
    command=[sys.executable,*map(str,arguments)]
    print('Running: '+' '.join(command),flush=True)
    if log is None:
        subprocess.run(command,cwd=cwd,check=True)
        return
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf-8') as stream:
        result=subprocess.run(command,cwd=cwd,stdout=stream,stderr=subprocess.STDOUT)
    print(log.read_text(encoding='utf-8')[-64000:],flush=True)
    if result.returncode:raise subprocess.CalledProcessError(result.returncode,command)


def create_environment():
    destination=Path(os.environ.get('RUNNER_TEMP',tempfile.gettempdir()))/'matterweave-ci-env'
    venv.EnvBuilder(with_pip=True).create(destination)
    scripts=destination/('Scripts' if os.name=='nt' else 'bin')
    path_file=os.environ.get('GITHUB_PATH')
    if path_file:
        with open(path_file,'a',encoding='utf-8') as stream:stream.write(str(scripts)+'\n')
    print(str(scripts),flush=True)


def dependencies(arrays):
    arguments=['-m','pip','install','.']
    if arrays:
        arguments[-1]='.[arrays]'
        if sys.version_info[:2]==(3,10):arguments.append('numpy==1.24.4')
    run(arguments)
    present=importlib.util.find_spec('numpy') is not None
    if present!=arrays:raise RuntimeError('CI dependency isolation does not match the selected arrays setting')
    print(json.dumps(dict(python=sys.version,arrays=present)),flush=True)


def archive_fixtures(archive,destination,*,all_files=False):
    """Copy regular test/example members without relying on platform tar tools."""
    destination=Path(destination).resolve();count=0
    with tarfile.open(archive,'r:gz') as source:
        for member in source.getmembers():
            parts=PurePosixPath(member.name).parts
            if len(parts)<2 or (not all_files and parts[1] not in ('tests','examples')):continue
            if '..' in parts or PurePosixPath(member.name).is_absolute():
                raise ValueError('archive fixture path escapes its source root')
            target=destination.joinpath(*parts[1:])
            if not target.resolve().is_relative_to(destination):raise ValueError('archive fixture path escapes validation directory')
            if member.isdir():target.mkdir(parents=True,exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True,exist_ok=True)
                with source.extractfile(member) as reader,target.open('wb') as writer:shutil.copyfileobj(reader,writer)
                count+=1
            else:raise ValueError('archive test fixtures must be regular files or directories')
    for required in ('tests/__init__.py','tests/fixtures/reaxff-acks2-water.json','examples/native-charged-chain.json'):
        if not (destination/required).is_file():raise ValueError('source archive is missing '+required)
    return count


def installed(distributions,logs):
    distributions=Path(distributions).resolve();logs=Path(logs).resolve()
    wheels=list(distributions.glob('*.whl'));archives=list(distributions.glob('*.tar.gz'))
    if len(wheels)!=1 or len(archives)!=1:raise ValueError('validation requires exactly one wheel and source archive')
    with zipfile.ZipFile(wheels[0]) as wheel:
        modules={p.name:p.read_bytes() for p in (ROOT/'matterweave').glob('*.py')}
        packaged={name.split('/')[-1] for name in wheel.namelist() if name.startswith('matterweave/') and name.endswith('.py')}
        if packaged!=set(modules):raise ValueError('wheel runtime module inventory differs from source')
        for name,data in modules.items():
            if wheel.read('matterweave/'+name)!=data:raise ValueError('wheel runtime differs from source: '+name)
    run(['-m','pip','install','--force-reinstall','--no-deps',wheels[0]])
    with tempfile.TemporaryDirectory(prefix='matterweave-installed-') as temporary:
        folder=Path(temporary);count=archive_fixtures(archives[0],folder)
        # An inherited checkout path could otherwise invalidate the isolation check.
        probe=('import pathlib,matterweave; p=pathlib.Path(matterweave.__file__).resolve(); '
               'assert not p.is_relative_to(pathlib.Path('+repr(str(ROOT/'matterweave'))+')), p; print(p)')
        original=os.environ.pop('PYTHONPATH',None)
        try:
            run(['-c',probe],cwd=folder,log=logs/'installed-import.log')
            run(['-m','unittest','discover','-s','tests'],cwd=folder,log=logs/'installed-tests.log')
            run(['-m','matterweave','chain','--steps','2'],cwd=folder,log=logs/'installed-cli.log')
        finally:
            if original is not None:os.environ['PYTHONPATH']=original
    print(json.dumps(dict(installed_runtime_modules=len(modules),archived_fixture_files=count)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('environment','install','source','build','installed'))
    parser.add_argument('--arrays',choices=('true','false'),default='false')
    parser.add_argument('--dist',type=Path,default=ROOT/'dist')
    parser.add_argument('--logs',type=Path,default=ROOT/'build/ci')
    args=parser.parse_args()
    if args.command=='environment':create_environment()
    elif args.command=='install':dependencies(args.arrays=='true')
    elif args.command=='source':
        run(['-m','unittest','devtools.test_tools','devtools.test_scientific_tools','devtools.test_ci_status'],log=args.logs/'tool-tests.log')
        run(['-m','unittest','discover','-s','tests'],log=args.logs/'source-tests.log')
    elif args.command=='build':
        run(['-m','pip','install','build'])
        run(['-m','build','--outdir',args.dist])
        with tempfile.TemporaryDirectory(prefix='matterweave-archive-docs-') as temporary:
            archive_fixtures(next(args.dist.glob('*.tar.gz')),temporary,all_files=True)
            run([Path(temporary)/'devtools/check_docs.py','--links-only'],cwd=temporary,log=args.logs/'archive-docs.log')
    else:installed(args.dist,args.logs)


if __name__=='__main__':main()

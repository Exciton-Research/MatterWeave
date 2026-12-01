#!/usr/bin/env python3
"""Verify distribution contents and record release readiness without publishing."""

import argparse
from email.parser import Parser
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
from urllib.parse import urlsplit
import zipfile

if __package__:
    from .ci_status import validate_receipt
else:
    from ci_status import validate_receipt


ROOT=Path(__file__).resolve().parents[1]


def digest(data):return hashlib.sha256(data).hexdigest()


def verify(distributions,final=False,ci_report=None):
    metadata=json.loads((ROOT/'release/metadata.json').read_text(encoding='utf-8'))
    version=re.search(r'^version = "([^"]+)"',(ROOT/'pyproject.toml').read_text(),re.M)[1]
    if metadata['version']!=version:raise ValueError('release metadata version differs from package version')
    pending=[]
    if not metadata.get('license'):pending.append('confirmed distribution license and LICENSE file')
    elif not (ROOT/'LICENSE').is_file():pending.append('LICENSE file for the confirmed license')
    if not metadata.get('authors'):pending.append('confirmed citation authors and CITATION.cff')
    elif not (ROOT/'CITATION.cff').is_file():pending.append('CITATION.cff with confirmed authors')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    ci=dict(state='not supplied')
    gates=[]
    if ci_report is not None:
        receipt=json.loads(Path(ci_report).read_text(encoding='utf-8'))
        try:
            validate_receipt(receipt,urlsplit(metadata['repository']).path.strip('/'),commit)
            ci=dict(state='success',head_sha=commit,successful_jobs=12,receipt_sha256=digest(Path(ci_report).read_bytes()))
        except (KeyError,ValueError,TypeError) as exc:
            state=receipt.get('state','invalid')
            ci=dict(state='invalid' if state=='success' else state,head_sha=receipt.get('head_sha'),reason=str(exc))
            gates.append('successful twelve-job CI receipt for the current commit')
    else:gates.append('successful twelve-job CI receipt for the current commit')
    if final and (pending or gates):raise ValueError('release requirements incomplete: '+', '.join(pending+gates))
    wheels=list(distributions.glob('*.whl'));archives=list(distributions.glob('*.tar.gz'))
    if len(wheels)!=1 or len(archives)!=1:raise ValueError('expected exactly one wheel and source archive')
    modules={p.name:p.read_bytes() for p in sorted((ROOT/'matterweave').glob('*.py'))}
    with zipfile.ZipFile(wheels[0]) as wheel,tarfile.open(archives[0]) as archive:
        root=archive.getnames()[0].split('/')[0]
        wheel_metadata=[name for name in wheel.namelist() if name.endswith('.dist-info/METADATA')]
        if len(wheel_metadata)!=1:raise ValueError('wheel requires exactly one package metadata record')
        for text in (wheel.read(wheel_metadata[0]).decode(),archive.extractfile(root+'/PKG-INFO').read().decode()):
            package=Parser().parsestr(text)
            if package['Name']!='matterweave' or package['Version']!=version:raise ValueError('artifact package name or version differs')
        wheel_modules={name.split('/')[-1] for name in wheel.namelist() if name.startswith('matterweave/') and name.endswith('.py')}
        archive_modules={name.split('/')[-1] for name in archive.getnames() if name.startswith(root+'/matterweave/') and name.endswith('.py')}
        if wheel_modules!=set(modules) or archive_modules!=set(modules):raise ValueError('artifact runtime module inventory differs')
        for name,data in modules.items():
            if wheel.read('matterweave/'+name)!=data:raise ValueError('wheel differs: '+name)
            if archive.extractfile(root+'/matterweave/'+name).read()!=data:raise ValueError('archive differs: '+name)
        required=('README.md','CHANGELOG.md','release/metadata.json','docs/examples.json','docs/fluid-free-energy.md',
                  'devtools/check_docs.py','tests/fixtures/reaxff-acks2-water.json','paper/manuscript.tex',
                  'paper/research-main.tex','paper/manuscript.pdf','paper/research-evidence.json',
                  'paper/software-validation.tex','paper/software-validation.pdf',
                  'paper/generated/numpy-throughput.tex','docs/softcore-benchmarks.md',
                  'paper/fluid-structure-figure.pdf','paper/fluid-overlap-figure.pdf','paper/fluid-free-energy-figure.pdf',
                  'benchmarks/results/softcore-numpy-throughput/results.json',
                  'benchmarks/results/fluid-free-energy/results.json','benchmarks/results/fluid-free-energy/samples.csv',
                  'benchmarks/results/fluid-free-energy/structure.csv')
        for path in required:
            if archive.extractfile(root+'/'+path).read()!=(ROOT/path).read_bytes():raise ValueError('archive documentation/fixture differs: '+path)
    dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip())
    if final and dirty:raise ValueError('final release requires a clean committed tree')
    return dict(version=version,commit=commit,working_tree_dirty=dirty,metadata_pending=pending,release_gates_pending=gates,ci=ci,
                status='draft' if pending or dirty or gates else 'ready for tag and archive publication',
                runtime_sha256={name:digest(data) for name,data in modules.items()},
                artifacts={p.name:dict(sha256=digest(p.read_bytes()),bytes=p.stat().st_size) for p in [*wheels,*archives]})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dist',type=Path,default=ROOT/'dist')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--final',action='store_true')
    parser.add_argument('--ci-report',type=Path)
    args=parser.parse_args()
    try:report=verify(args.dist,args.final,args.ci_report)
    except ValueError as exc:parser.error(str(exc))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:value for key,value in report.items() if key!='runtime_sha256'},indent=2))


if __name__=='__main__':main()

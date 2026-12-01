#!/usr/bin/env python3
"""Read GitHub Actions results for an exact commit and verify all matrix jobs."""

import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.error import HTTPError,URLError
from urllib.parse import urlencode,urlsplit
from urllib.request import Request,urlopen


ROOT=Path(__file__).resolve().parents[1]
WORKFLOW='.github/workflows/package.yml'
REQUIRED_STEPS=('Test supported runtime','Check documentation links and complete examples',
                'Check generated API parameters','Build source and wheel distributions',
                'Validate the source archive and installed wheel')


def expected_jobs():
    return {f'package ({os_name}, {version}, {arrays})' for os_name in ('ubuntu-latest','macos-latest','windows-latest')
            for version in ('3.10','3.14') for arrays in ('false','true')}


def assess(run,jobs,repository,sha):
    if run.get('head_sha')!=sha or run.get('head_repository',{}).get('full_name','').lower()!=repository.lower():
        raise ValueError('CI run does not identify the requested repository and commit')
    if run.get('path','').split('@')[0]!=WORKFLOW or run.get('event') not in ('push','workflow_dispatch'):
        raise ValueError('CI run is not the requested package workflow')
    latest={}
    for job in jobs:
        if job['name'] not in latest or job['id']>latest[job['name']]['id']:latest[job['name']]=job
    selected=list(latest.values());names=set(latest);required=expected_jobs()
    good=[]
    for job in selected:
        steps={step['name']:step for step in (job.get('steps') or [])}
        if (job.get('head_sha')==sha and job.get('status')=='completed' and job.get('conclusion')=='success'
                and all(name in steps and steps[name].get('status')=='completed' and steps[name].get('conclusion')=='success' for name in REQUIRED_STEPS)):
            good.append(job['name'])
    if run.get('status')!='completed':state='pending'
    elif run.get('conclusion')=='success' and names==required and set(good)==required:state='success'
    else:state='failure'
    return dict(state=state,repository=repository,head_sha=sha,workflow_path=WORKFLOW,
                expected_jobs=len(required),successful_jobs=len(set(good)&required),missing_jobs=sorted(required-names),
                job_attempt_selection='highest job id per matrix name across all run attempts',run=run,jobs=selected)


def validate_receipt(report,repository,sha):
    if report.get('repository','').lower()!=repository.lower() or report.get('head_sha')!=sha:
        raise ValueError('CI receipt belongs to a different repository or commit')
    if report.get('workflow_path')!=WORKFLOW or report.get('state')!='success':
        raise ValueError('CI receipt does not report a successful package workflow')
    checked=assess(report['run'],report['jobs'],repository,sha)
    if checked['state']!='success':raise ValueError('CI receipt does not contain twelve successful required matrix jobs and steps')


def token():
    value=os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    if not value and shutil.which('gh'):
        result=subprocess.run(['gh','auth','token'],capture_output=True,text=True)
        if not result.returncode:value=result.stdout.strip()
    return value


def fetch(repository,sha):
    credential=token();base='https://api.github.com/repos/'+repository
    def get(path):
        headers={'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2026-03-10','User-Agent':'matterweave-ci-check'}
        if credential:headers['Authorization']='Bearer '+credential
        with urlopen(Request(base+path,headers=headers),timeout=30) as response:return json.load(response)
    try:
        response=get('/actions/runs?'+urlencode(dict(head_sha=sha,per_page=100)))
        runs=[run for run in response['workflow_runs'] if run.get('head_sha')==sha and
              run.get('path','').split('@')[0]==WORKFLOW and run.get('event') in ('push','workflow_dispatch')]
        if not runs:return dict(state='pending',repository=repository,head_sha=sha,workflow_path=WORKFLOW,reason='no package workflow run is visible for this commit')
        run=max(runs,key=lambda value:(value.get('updated_at',''),value['id']));jobs=[]
        for page in range(1,21):
            batch=get('/actions/runs/'+str(run['id'])+'/jobs?'+urlencode(dict(filter='all',per_page=100,page=page)))['jobs']
            jobs.extend(batch)
            if len(batch)<100:break
        else:raise ValueError('workflow job pagination exceeded the verification limit')
        clean_run={key:run.get(key) for key in ('id','head_sha','head_repository','path','status','conclusion','event','run_attempt','html_url','updated_at')}
        clean_jobs=[{key:job.get(key) for key in ('id','name','head_sha','status','conclusion','html_url','steps')} for job in jobs]
        return assess(clean_run,clean_jobs,repository,sha)
    except HTTPError as exc:
        return dict(state='unavailable',repository=repository,head_sha=sha,workflow_path=WORKFLOW,http_status=exc.code,
                    reason='GitHub API access is unavailable. Private repositories require authenticated Actions read access; configure GH_TOKEN or gh auth login outside chat.')
    except (URLError,TimeoutError,ValueError) as exc:
        return dict(state='unavailable',repository=repository,head_sha=sha,workflow_path=WORKFLOW,reason=type(exc).__name__+' while reading CI results')


def main():
    metadata=json.loads((ROOT/'release/metadata.json').read_text())
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',default=urlsplit(metadata['repository']).path.strip('/'))
    parser.add_argument('--sha',default='HEAD');parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--wait-seconds',type=int,default=0);parser.add_argument('--require-success',action='store_true')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',args.repo):parser.error('repository must be OWNER/NAME')
    sha=subprocess.check_output(['git','rev-parse','--verify',args.sha+'^{commit}'],cwd=ROOT,text=True).strip()
    deadline=time.monotonic()+max(0,args.wait_seconds)
    while True:
        report=fetch(args.repo,sha);report['checked_utc']=datetime.now(timezone.utc).isoformat()
        args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({key:report[key] for key in ('state','head_sha','successful_jobs','expected_jobs','reason') if key in report}),flush=True)
        if report['state']!='pending' or time.monotonic()>=deadline:break
        time.sleep(min(15,max(0,deadline-time.monotonic())))
    if args.require_success and report['state']!='success':raise SystemExit(1)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Finish registered copper analyses and local reports after fixed cohorts end.

This program changes no MD inputs, stopping rules, windows or decisions.
It never creates workflows, publishes external files, commits or pushes.
"""

import argparse
from datetime import datetime,timezone
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from benchmarks.research_paths import research_papers
from benchmarks import copper_precision as study
from benchmarks.publish_copper_precision import artifacts,read
from benchmarks.research_followup import digest,write_json

ROOT=study.ROOT
PROGRAMS=('benchmarks/copper_precision_completion.py','benchmarks/verify_copper_precision.py',
    'benchmarks/publish_copper_precision.py','benchmarks/copper_precision_stress.py',
    'benchmarks/copper_density_response.py','benchmarks/copper_density_symmetry.py',
    'benchmarks/protocols/copper-density-response-protocol.json','paper/generate_copper_precision.py',
    'paper/verify_copper_precision_documents.py','paper/templates/copper-precision-article.tex',
    'paper/templates/copper-precision-si.tex','paper/references.bib','devtools/build_precision_media.py',
    'devtools/check_docs.py','paper/verify_documents.py',
    'tests/test_copper_precision.py','tests/test_copper_native_precision.py',
    'tests/test_copper_precision_verification.py','tests/test_copper_density_symmetry.py',
    'tests/test_copper_precision_stress.py')


def now(): return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    temporary=path.with_name(path.name+'.tmp'); write_json(temporary,value); temporary.replace(path)


def readable(path):
    try: return read(path)
    except (FileNotFoundError,json.JSONDecodeError): return None


def secondary(base,results):
    out=results/'copper-precision-secondary'; density=base/'copper-density-response'
    primary=base/'copper-precision-analysis/analysis.json'; report=read(density/'analysis.json')
    stress=base/'copper-precision-stress.json'; control=base/'copper-density-symmetry-final.json'
    if (report['primary_analysis_sha256']!=digest(primary) or len(report['cases'])!=256
            or read(stress)['inputs']['analysis_sha256']!=digest(primary)
            or not read(control)['passed']): raise ValueError('Complete matched secondary results required')
    if out.exists(): raise ValueError('Fresh secondary publication required')
    out.mkdir(parents=True); shutil.copytree(density,out/'density')
    (out/'stress-conventions.json.gz').write_bytes(gzip.compress(stress.read_bytes(),mtime=0))
    shutil.copy2(control,out/'density-static-controls.json')
    shutil.copy2(ROOT/'benchmarks/protocols/copper-density-response-protocol.json',out/'copper-density-response-protocol.json')
    (out/'README.md').write_text('# Secondary copper precision interpretations\n\n'
        'Complete pressure-corrected paths and guarded fractions, plus the registered secondary '
        'density-displacement interpretation. The primary source analysis is identified by hash. '
        'All 256 declared Langevin case observations are retained. No new trajectories, '
        'independent parents, primary criteria or unique electronic mechanisms are introduced.\n',encoding='ascii')
    write_json(out/'evidence.json',dict(artifacts=artifacts(out),primary_analysis_sha256=digest(primary),
        helper_sha256={name:digest(ROOT/name) for name in PROGRAMS},full_raw_public=False))
    return out


def documentation(results,paper,media):
    from papers.generate_copper_precision import verified
    main=verified(results/'copper-precision'); native=verified(results/'copper-native-precision')
    if len(main['cases'])!=576 or len(native['cases'])!=32 or not read(media/'verification.json')['passed']:
        raise ValueError('Complete verified results and media required for documentation')
    report=(paper/'copper-precision-results.md').read_text()
    report+='\n![Complete microscopic interactions](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-precision-interaction.png)\n\n'
    report+='![Fixed primary sensitivity comparisons](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-precision-diagnostics.png)\n\n'
    report+='![Recorded main A crystal motion](media/precision/main-A.gif)\n\n'
    report+='![Recorded main C crystal motion](media/precision/main-C.gif)\n\n'
    report+='The full videos retain all primary frames: [main A](media/precision/main-A.mp4), '
    report+='[main C](media/precision/main-C.mp4), [native warm](media/precision/warm-native.mp4) '
    report+='and [source warm](media/precision/warm-lammps.mp4). Each GIF shows the first 81 primary frames. '
    report+='No interpolation is used; motion illustrates a trajectory, not equilibration.\n'
    (ROOT/'docs/copper-precision-results.md').write_text(report,encoding='ascii')
    index=ROOT/'docs/README.md'; text=index.read_text(); link='- [Completed copper precision results](copper-precision-results.md)'
    if link not in text: text+='\n'+link+'\n'; index.write_text(text,encoding='ascii')
    guide=ROOT/'docs/copper-precision-reporting.md'; text=guide.read_text()
    text=text.replace('The independent precision campaigns are running.',
        'The independent precision campaigns have completed their fixed endpoints; '
        'see the [complete outcomes](copper-precision-results.md).')
    text=text.replace('The active\npaper PDFs retain the earlier findings until the new cohorts finish and pass\nintegrity checks.',
        'The active\npaper PDFs now use the complete verified precision outcomes, including every\nfailed and inconclusive comparison.')
    guide.write_text(text,encoding='ascii')
    readme=ROOT/'README.md'; text=readme.read_text()
    start='<!-- copper-precision-results:start -->'; end='<!-- copper-precision-results:end -->'
    if text.count(start)!=1 or text.count(end)!=1: raise ValueError('Preserve the README precision section markers')
    replacement=('The [independent precision studies](docs/copper-precision-results.md) have completed '
        '64 fresh NPT preparations, 576 source four-corner branches and 32 native/source warm branches. '
        'The complete results retain the original margin and every inconclusive comparison. '
        'The companion reuses sixteen main warm parents. Full parent analyses and an explicit raw subset '
        'are published; the remaining full raw arrays are retained locally by hash.\n\n'
        '![Full microscopic four-corner interactions](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-precision-interaction.png)\n\n'
        '![Recorded 300 K primary crystal motion](docs/media/precision/main-A.gif)\n\n'
        '![Recorded 600 K primary crystal motion](docs/media/precision/main-C.gif)\n\n'
        'These GIFs show the first 81 recorded primary frames, without interpolation. '
        'The [full videos and interpretation](docs/copper-precision-results.md) distinguish recorded motion '
        'from ensemble uncertainty and sampling convergence.')
    before,remaining=text.split(start); _,after=remaining.split(end)
    readme.write_text(before+start+'\n'+replacement+'\n'+end+after,encoding='ascii')


def peers(base):
    for name,target,module in (
            ('copper-precision-collector',base/'copper-precision/collection.json','copper_precision'),
            ('copper-precision-analyzer',base/'copper-precision-analysis/analysis.json','copper_precision_analysis'),
            ('copper-native-precision-collector',base/'copper-native-precision/collection.json','copper_native_precision'),
            ('copper-native-precision-analyzer',base/'copper-native-precision-analysis/analysis.json','copper_native_precision_analysis')):
        metadata=base/(name+'-process.json')
        if readable(target) is not None or not metadata.exists(): continue
        pid=read(metadata)['pid']; proc=Path('/proc')/str(pid)
        try:
            os.kill(pid,0); command=(proc/'cmdline').read_bytes().decode(errors='replace')
            state=(proc/'stat').read_text().split(') ',1)[1].split()[0]
            if module not in command or state=='Z': raise ProcessLookupError(pid)
        except (ProcessLookupError,FileNotFoundError):
            raise RuntimeError('Registered process exited before its final report: '+name)


def complete(base,results,paper,media,out,tex_engine,workers,watch,resume):
    all_programs=set(PROGRAMS)
    for cohort in ('copper-precision','copper-native-precision'):
        environment=read(base/cohort/'environment.json')
        all_programs.update(environment['helpers']); all_programs.update(environment['runtime'])
    helpers={name:digest(ROOT/name) for name in sorted(all_programs)}
    for name in helpers:
        if subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)!=(ROOT/name).read_bytes():
            raise ValueError('Commit the completion pipeline before execution: '+name)
    stamp=dict(helpers_sha256=helpers,base=str(base),results=str(results),paper=str(paper),media=str(media),
        python=sys.executable,tex_engine=str(tex_engine),tex_engine_sha256=digest(tex_engine),workers=workers,
        research_test_logs_sha256={str(base/name):digest(base/name) for name in
            ('copper-precision-research-tests314.log','copper-precision-research-tests310.log')})
    if out.exists():
        if not resume or read(out/'environment.json')!=stamp: raise ValueError('Fresh completion run or unchanged explicit resume required')
    else:
        out.mkdir(parents=True); (out/'stages').mkdir(); (out/'logs').mkdir(); write_json(out/'environment.json',stamp)
    py=sys.executable; steps=[]
    def add(name,dependencies,command,outputs): steps.append(dict(name=name,dependencies=dependencies,command=list(map(str,command)),outputs=outputs))
    main=base/'copper-precision'; ma=base/'copper-precision-analysis'; native=base/'copper-native-precision'; na=base/'copper-native-precision-analysis'
    main_proof=base/'copper-precision-verification.json'; native_proof=base/'copper-native-precision-verification.json'
    mp=results/'copper-precision'; npub=results/'copper-native-precision'; sec=results/'copper-precision-secondary'
    add('parents',[],[py,'-m','benchmarks.verify_copper_precision','main','--data',main,'--parents-only','--workers',workers,'--out',base/'copper-precision-final-parent-verification.json'],[base/'copper-precision-final-parent-verification.json'])
    for kind,data,analysis,proof,pub in (('main',main,ma,main_proof,mp),('native',native,na,native_proof,npub)):
        add(kind+'-raw',[],[py,'-m','benchmarks.verify_copper_precision',kind,'--data',data,'--analysis',analysis,'--workers',workers,'--out',proof],[proof])
        add(kind+'-public',[kind+'-raw'],[py,'-m','benchmarks.publish_copper_precision','publish','--kind',kind,'--data',data,'--analysis',analysis,'--verification',proof,'--gates',base/(data.name+'-registered-gates'),'--out',pub],[pub/'publication-verification.json',pub/'evidence.json'])
        add(kind+'-archive',[kind+'-public'],[py,'-m','benchmarks.publish_copper_precision','archive','--data',data,'--out',base/(data.name+'-raw.tar')],[base/(data.name+'-raw.tar.json')])
    add('stress',['main-raw'],[py,'-m','benchmarks.copper_precision_stress','--analysis',ma,'--out',base/'copper-precision-stress.json'],[base/'copper-precision-stress.json'])
    add('density-static',['main-raw'],[py,'-m','benchmarks.copper_density_symmetry','--out',base/'copper-density-symmetry-final.json'],[base/'copper-density-symmetry-final.json'])
    add('density',['main-raw'],[py,'-m','benchmarks.copper_density_response','--data',main,'--analysis',ma,'--out',base/'copper-density-response','--workers',workers],[base/'copper-density-response/analysis.json'])
    add('secondary',['stress','density-static','density'],[py,'-m','benchmarks.copper_precision_completion','secondary','--base',base,'--results',results],[sec/'evidence.json'])
    add('figures',['main-public','native-public','secondary'],[py,'-m','papers.generate_copper_precision','--main',mp,'--native',npub,'--stress',sec/'stress-conventions.json.gz','--density',sec/'density','--out',paper,'--render-manuscripts'],[paper/'copper-precision-evidence.json',paper/'copper-elasticity.tex',paper/'copper-confirmation-si.tex'])
    add('media',['main-public','native-public'],[py,'-m','devtools.build_precision_media','--main',mp,'--native',npub,'--out',media],[media/'verification.json',media/'manifest.json'])
    add('documentation',['figures','media'],[py,'-m','benchmarks.copper_precision_completion','documentation','--results',results,'--paper',paper,'--media',media],[ROOT/'docs/copper-precision-results.md'])
    for stem in ('copper-elasticity','copper-confirmation-si'):
        add(stem+'-pdf',['figures'],[tex_engine,'--keep-logs','--outdir',paper,paper/(stem+'.tex')],[paper/(stem+'.pdf'),paper/(stem+'.log'),paper/(stem+'.blg')])
    add('docs',['documentation'],[py,'devtools/check_docs.py','--logs',out/'tutorial-logs'],[out/'logs/docs.log'])
    add('documents',['docs','media','copper-elasticity-pdf','copper-confirmation-si-pdf'],
        [py,'-m','paper.verify_copper_precision_documents','--main',mp,'--native',npub,'--paper',paper,
         '--docs-report',out/'logs/docs.log','--test314',base/'copper-precision-research-tests314.log',
         '--test310',base/'copper-precision-research-tests310.log','--media',media],
        [paper/'copper-elasticity-verification.json',paper/'copper-confirmation-si-verification.json'])
    done={}
    for step in steps:
        receipt=out/'stages'/(step['name']+'.json')
        if receipt.exists():
            row=read(receipt)
            if row['command']!=step['command'] or any(digest(Path(p))!=sha for p,sha in row['outputs_sha256'].items()):
                raise ValueError('Completed stage changed: '+step['name'])
            done[step['name']]=row
    try:
        def unchanged():
            for name,sha in helpers.items():
                if digest(ROOT/name)!=sha: raise ValueError('Pinned program changed during completion: '+name)
            for name,sha in stamp['research_test_logs_sha256'].items():
                if digest(name)!=sha: raise ValueError('Pinned research test receipt changed: '+name)
        while len(done)<len(steps):
            unchanged()
            for folder in (main,native):
                if list(folder.glob('*-failure.json')): raise ValueError('Retained collection failure requires inspection')
            peers(base); progressed=False
            for step in steps:
                name=step['name']
                if name in done or any(d not in done for d in step['dependencies']): continue
                if name=='parents' and readable(main/'parents-collection.json') is None: continue
                if name in ('main-raw','native-raw'):
                    data,analysis=(main,ma) if name=='main-raw' else (native,na)
                    if readable(data/'collection.json') is None or readable(analysis/'analysis.json') is None: continue
                unchanged()
                started=now(); print(json.dumps(dict(stage=name,status='started',time=started)),flush=True)
                atomic_json(out/'status.json',dict(status='running',stage=name,completed_stages=list(done),time=started))
                log=out/'logs'/(name+'.log')
                with log.open('w') as stream:
                    subprocess.run(step['command'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
                row=dict(passed=True,command=step['command'],started=started,finished=now(),log_sha256=digest(log),
                    outputs_sha256={str(p):digest(p) for p in step['outputs']})
                write_json(out/'stages'/(name+'.json'),row); done[name]=row; progressed=True
                print(json.dumps(dict(stage=name,status='passed',time=now())),flush=True)
            if len(done)==len(steps): break
            counts={name:len(list((base/name).glob('raw/**/complete.json'))) for name in ('copper-precision','copper-native-precision')}
            atomic_json(out/'status.json',dict(status='awaiting_fixed_cohorts',completed_stages=list(done),
                completed_case_receipts=counts,time=now(),scientific_resolution_claimed=False))
            if not watch: raise ValueError('Registered cohorts still incomplete; use --watch for automatic completion')
            if not progressed: time.sleep(30)
        unchanged()
        result=dict(passed=True,status='local_reports_complete',stages=done,finished=now(),environment_sha256=digest(out/'environment.json'),
            scope='Complete local analysis, bounded public evidence, papers and recorded media. No external upload, '
            'Git commit/push, canonical-sampling guarantee or requirement that every scientific comparison pass. '
            'Author metadata remains pending; generated outcomes require scientific review before external submission.')
        atomic_json(out/'completion.json',result); atomic_json(out/'status.json',dict(status='local_reports_complete',time=now(),stages=len(done)))
    except Exception as error:
        atomic_json(out/'failure.json',dict(error=str(error),time=now(),completed_stages=list(done),traceback=traceback.format_exc()))
        atomic_json(out/'status.json',dict(status='failed',error=str(error),time=now())); raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('action',choices=('run','secondary','documentation'))
    parser.add_argument('--base',type=Path,default=ROOT/'build'); parser.add_argument('--results',type=Path,default=ROOT/'benchmarks/results')
    parser.add_argument('--paper',type=Path,default=research_papers()); parser.add_argument('--media',type=Path,default=ROOT/'docs/media/precision')
    parser.add_argument('--out',type=Path,default=ROOT/'build/copper-precision-completion'); parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--tex-engine',type=Path); parser.add_argument('--watch',action='store_true'); parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.action=='secondary': secondary(args.base.resolve(),args.results.resolve())
    elif args.action=='documentation': documentation(args.results.resolve(),args.paper.resolve(),args.media.resolve())
    else:
        engine=args.tex_engine or Path(shutil.which('tectonic') or '/tmp/tectonic')
        if not engine.is_file() or args.workers<1: parser.error('Existing Tectonic executable and positive workers required')
        complete(args.base.resolve(),args.results.resolve(),args.paper.resolve(),args.media.resolve(),args.out.resolve(),engine.resolve(),args.workers,args.watch,args.resume)

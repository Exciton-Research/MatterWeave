#!/usr/bin/env python3
"""Generate manuscript numbers and plots' data from the frozen audit evidence.

No simulations are run. Runtime hashes must still match the audited snapshot.
Run from the repository root: python3 paper/generate_results.py
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
SOURCES = {
    'report': 'benchmarks/results/audit-fixes/report.json',
    'audit': 'benchmarks/results/audit-fixes/audit.json',
    'before_audit': 'benchmarks/results/scope-audit/audit.json',
    'before_performance': 'benchmarks/results/scope-audit/performance.json',
    'performance': 'benchmarks/results/audit-fixes/performance.json',
    'bitwise': 'benchmarks/results/audit-fixes/bitwise-continuation.json',
    'source': 'benchmarks/results/audit-fixes/source-multistate/results.json',
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical-snapshot',action='store_true',help='verify the original runtime against its recorded Git commit instead of the current runtime')
    args=parser.parse_args()
    data={name:json.loads((ROOT/path).read_text()) for name,path in SOURCES.items()}
    provenance=json.loads((ROOT/'benchmarks/results/audit-fixes/git-provenance.json').read_text())
    commit=provenance['corrected_runtime_commit']
    for name,digest in data['audit']['module_sha256'].items():
        content=subprocess.check_output(['git','show',commit+':matterweave/'+name],cwd=ROOT) if args.historical_snapshot else (ROOT/'matterweave'/name).read_bytes()
        assert hashlib.sha256(content).hexdigest()==digest, 'runtime differs from audited snapshot: '+name
    report=data['report'];before={(v['family'],v['particles']):v for v in data['before_performance']['cases']}
    generated=PAPER/'generated';generated.mkdir(exist_ok=True)
    rows=[]
    for current in data['performance']['cases']:
        original=before[current['family'],current['particles']];steps=data['performance']['environment']['steps']
        row=dict(family=current['family'],particles=current['particles'])
        for name,record,key in (('before',original,'softcore'),('corrected',current,'softcore'),('ordinary',current,'ordinary')):
            trials=[steps/value for value in record['trials_seconds'][key]];central=median(trials)
            row.update({name:central,name+'_minus':central-min(trials),name+'_plus':max(trials)-central})
        row['speedup']=row['corrected']/row['before'];rows.append(row)
    for family in ('lj','charmm'):
        selected=[v for v in rows if v['family']==family]
        with (generated/(family+'-throughput.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(selected[0]),lineterminator='\n');writer.writeheader();writer.writerows(selected)
    performance=['\\begin{tabular}{llrrrr}','\\toprule','Family & $N$ & Before & Corrected & Ordinary & Speedup \\\\','\\midrule']
    for row in rows:
        performance.append(f"{row['family'].upper()} & {row['particles']} & {row['before']:.3f} & {row['corrected']:.3f} & {row['ordinary']:.1f} & {row['speedup']:.2f} \\\\")
    performance.extend(('\\bottomrule','\\end{tabular}'))
    (generated/'performance-table.tex').write_text('\n'.join(performance)+'\n')
    matrix=['\\begin{tabular}{llllrr}','\\toprule','Python & NumPy & Code & Fixtures & Cases & Skips \\\\','\\midrule']
    for row in report['tests']:
        installed='installed' in row['execution'];matrix.append(f"{row['python']} & {row['numpy']} & {'wheel' if installed else 'source'} & {'archive' if installed else 'checkout'} & {row['tests']} & {row['skipped']} \\\\")
    matrix.extend(('\\bottomrule','\\end{tabular}'))
    (generated/'validation-table.tex').write_text('\n'.join(matrix)+'\n')
    scalars=dict(AuditTests=report['tests'][0]['tests'],AuditArraySkips=757,AuditSourceControls=report['source_controls'],AuditSourceFrames=report['source_frames'],AuditPartitions=report['independent_partitions'],AuditContinuations=report['baseline_exact_continuations'],AuditBlocks=data['bitwise']['arrays_and_metadata_checked'])
    (generated/'numbers.tex').write_text(''.join('\\newcommand{\\'+name+'}{'+str(value)+'}\n' for name,value in scalars.items()))
    evidence=dict(snapshot='2026-11-30',runtime_commit=commit,runtime_modules_sha256=data['audit']['module_sha256'],inputs={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in SOURCES.values()},claims=dict(test_matrix=report['tests'],source_controls=report['source_controls'],source_frames=report['source_frames'],source_maxima=report['source_maxima'],independent_partition_max_error=report['independent_partition_max_error'],continuations=report['baseline_exact_continuations'],bitwise_blocks=data['bitwise']['arrays_and_metadata_checked'],performance=rows,corrected_mbar=data['audit']['mbar'],original_mbar=data['before_audit']['mbar']),limits=dict(timing_error_bars='minimum and maximum of three trials, not confidence intervals',hardware='single CPU affinity recorded; CPU model was not stored in the original timing artifact',remote_ci='configured and checked locally, not executed remotely'))
    (PAPER/'evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(dict(runtime_modules_verified=len(data['audit']['module_sha256']),performance_rows=len(rows),complete=True)))


if __name__=='__main__':main()

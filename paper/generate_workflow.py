#!/usr/bin/env python3
"""Build scientific-example tables and plot data from the sampled evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

if __package__:
    from .provenance import verify_runtime
else:
    from provenance import verify_runtime


ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical-snapshot',action='store_true');args=parser.parse_args()
    source=ROOT/'benchmarks/results/harmonic-free-energy/results.json'
    report=json.loads(source.read_text(encoding='utf-8'))
    verify_runtime(report['environment']['module_sha256'],historical=args.historical_snapshot)
    generated=ROOT/'paper/generated';generated.mkdir(exist_ok=True)
    rows=[];table=['\\begin{tabular}{rrrr}','\\toprule',r'$\Delta t$ & TI & BAR & $|\mathrm{BAR}-\mathrm{MBAR}|$ \\',r'\midrule']
    for case in report['cases']:
        for sample in case['convergence']:
            row=dict(dt=case['dt'],samples=sample['samples_per_window'])
            for name in ('ti','bar'):
                row[name]=sample[name]['mean'];row[name+'_error']=(sample[name]['upper']-sample[name]['lower'])/2
            rows.append(row)
        row=rows[-1]
        mantissa,exponent=f"{case['bar_mbar_api_difference']:.1e}".split('e')
        difference=mantissa+r'\times 10^{'+str(int(exponent))+'}'
        table.append(f"{case['dt']:.2f} & ${row['ti']:.4f} \\pm {row['ti_error']:.4f}$ & ${row['bar']:.4f} \\pm {row['bar_error']:.4f}$ & ${difference}$ \\\\")
    table.extend((r'\bottomrule',r'\end{tabular}'))
    (generated/'workflow-table.tex').write_text('\n'.join(table)+'\n')
    for case in report['cases']:
        selected=[row for row in rows if row['dt']==case['dt']]
        with (generated/f"workflow-{case['dt']:.2f}.csv").open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(selected)
    evidence=dict(input=str(source.relative_to(ROOT)),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  exact_free_energy=report['exact_free_energy'],settings=report['settings'],uncertainty=report['uncertainty'],runtime_modules_sha256=report['environment']['module_sha256'],summary=rows)
    (ROOT/'paper/workflow-evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print('Verified sampled runtime and generated nine convergence rows')


if __name__=='__main__':main()

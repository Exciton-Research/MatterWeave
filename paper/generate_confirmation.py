#!/usr/bin/env python3
"""Generate finite-size confirmation tables and physical figure data."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean,stdev
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
if __package__:
    from .generate_research import center,sci,table,uncertainty
    from .provenance import verify_runtime
else:
    from generate_research import center,sci,table,uncertainty
    from provenance import verify_runtime
GENERATED=ROOT/'paper/generated'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(historical=False):
    protocol_path=ROOT/'paper/confirmation-protocol.json';protocol=json.loads(protocol_path.read_text())
    macros={};summary=[];inputs={str(protocol_path.relative_to(ROOT)):digest(protocol_path)}
    endpoints=[];costs=[];structure=[];work=[];prefix=[]
    tex=[r'\begin{tabular}{rrrr}',r'\toprule',r'$N$ & Seven windows & Eight windows & $R$ [bootstrap interval] \\',r'\midrule']
    diag=[r'\begin{tabular}{rrrrr}',r'\toprule',r'$N$ & Coarse minimum $O$ & Refined minimum $O$ & Selected frames & Structure $R$ \\',r'\midrule']
    numerics=[r'\begin{tabular}{rrrrr}',r'\toprule',r'$N$ & Failed (8/7 states) & Max. $|\delta F|/N$ & Reference log flow & Default log flow \\',r'\midrule']
    controls=[r'\begin{tabular}{rrr}',r'\toprule',r'$N$ & Ideal pressure & Ordinary-LJ endpoint discrepancy \\',r'\midrule']
    all_errors=[]
    for position,n in enumerate(protocol['particle_counts']):
        folder=ROOT/f'benchmarks/results/fluid-confirmation-{n}'
        report=json.loads((folder/'results.json').read_text());settings=report['settings'];case=report['cases'][0];replicas=case['replicas']
        independent=json.loads((folder/'validation.json').read_text());sensitivity=json.loads((folder/'summary.json').read_text())
        assert settings['particles']==n and settings['replicas']==8 and len(replicas)==8
        for key in ('activations','timesteps','burn_time','production_time','sample_interval','density','temperature','window_seed_offsets'):
            assert settings[key]==protocol[key],key
        assert settings['seed_base']==protocol['seed_base']+position*protocol['particle_seed_spacing']
        assert report['environment']['protocol_sha256']==digest(protocol_path)
        assert independent['results_sha256']==digest(folder/'results.json')
        assert independent['samples_sha256']==report['samples_sha256']
        assert sensitivity['source_results_sha256']==digest(folder/'results.json')
        assert independent['environment']['pymbar']=='4.0.3'
        assert len(independent['cases'][0]['replicas'])==8
        for name in ('samples','structure'):assert digest(folder/(name+'.csv'))==report[name+'_sha256']
        hashes=report['environment']['environment']['module_sha256']
        verify_runtime(hashes,historical=historical,commit=protocol['runtime_commit'])
        assert hashes==report['analysis_environment']['module_sha256']
        for filename in ('results.json','validation.json','summary.json','environment.json','samples.csv','structure.csv'):
            path=folder/filename;inputs[str(path.relative_to(ROOT))]=digest(path)
        for item in independent['cases'][0]['replicas']:
            all_errors.extend(item[name] for name in ('refined','coarse'))
        checks=[item[name] for item in independent['cases'][0]['replicas'] for name in ('refined','coarse')]
        failures={name:sum(not item[name]['passed'] for item in independent['cases'][0]['replicas']) for name in ('refined','coarse')}
        numerics.append(f"{n} & {failures['refined']}/{failures['coarse']} & ${sci(max(item['maximum_profile_error'] for item in checks))}$ & ${sci(max(item['source_cut_flow']['maximum_absolute_log_flow_imbalance'] for item in checks))}$ & ${sci(max(item['independent_cut_flow']['maximum_absolute_log_flow_imbalance'] for item in checks))}$ " + r'\\')
        old=case['paired_coarse_mbar'];new=case['mbar_per_particle'];ratio=case['cost_normalized_variance']
        pressure=case['ideal_pressure'];endpoint_error=max(row['maximum_absolute_error'] for row in report['environment']['ordinary_endpoint_controls'])
        controls.append(f"{n} & ${pressure['mean']:.4f} \\pm {uncertainty(pressure):.4f}$ & ${sci(endpoint_error)}$ " + r'\\')
        lower,upper=ratio['paired_bootstrap_interval'];struct=sensitivity['summary']['structural_cost']
        endpoints.append(dict(particles=n,coarse=old['mean'],coarse_error=uncertainty(old),refined=new['mean'],refined_error=uncertainty(new)))
        has_structure=struct['status']=='complete'
        costs.append(dict(particles=n,primary=ratio['ratio'],primary_lower=ratio['ratio']-lower,primary_upper=upper-ratio['ratio'],
                          structural=struct['ratio'] if has_structure else float('nan'),
                          structural_lower=struct['ratio']-struct['paired_bootstrap_interval'][0] if has_structure else float('nan'),
                          structural_upper=struct['paired_bootstrap_interval'][1]-struct['ratio'] if has_structure else float('nan')))
        selected=[value for replica in replicas for value in replica['selected_counts']]
        coarse_links=[mean(r['paired_coarse']['overlap']['adjacent'][j] for r in replicas) for j in range(6)]
        refined_links=[mean(r['overlap']['adjacent'][j] for r in replicas) for j in range(7)]
        tex.append(f"{n} & ${old['mean']:.4f} \\pm {uncertainty(old):.4f}$ & ${new['mean']:.4f} \\pm {uncertainty(new):.4f}$ & {ratio['ratio']:.3f} [{lower:.3f}, {upper:.3f}] " + r'\\')
        structure_text=f"{struct['ratio']:.3f}" if has_structure else 'unavailable'
        diag.append(f"{n} & ${sci(min(coarse_links))}$ & ${sci(min(refined_links))}$ & {min(selected)}--{max(selected)} & {structure_text} " + r'\\')
        label=('Small','Medium','Large')[position]
        for key,value in dict(F=new['mean'],FError=uncertainty(new),CoarseF=old['mean'],CoarseFError=uncertainty(old),Change=case['paired_endpoint_change']['mean'],ChangeError=uncertainty(case['paired_endpoint_change']),R=ratio['ratio'],RLower=lower,RUpper=upper,CoarseOverlap=min(coarse_links),RefinedOverlap=min(refined_links)).items():
            macros['Confirm'+key+label]=format(value,'.4f') if key in ('F','FError','CoarseF','CoarseFError','Change','ChangeError') else (sci(value) if 0<abs(value)<.001 or abs(value)>=1e4 else format(value,'.3g'))
        macros['ConfirmSelectedMin'+label]=str(min(selected));macros['ConfirmSelectedMax'+label]=str(max(selected))
        if has_structure:
            macros['ConfirmStructureR'+label]=format(struct['ratio'],'.3f')
            macros['ConfirmStructureRLower'+label]=format(struct['paired_bootstrap_interval'][0],'.3f')
            macros['ConfirmStructureRUpper'+label]=format(struct['paired_bootstrap_interval'][1],'.3f')
        grid=settings['activations'];coordination=dict(particles=n)
        for name,activation in (('low',.2),('mid',.3),('high',.4)):
            i=grid.index(activation);value,error=center([r['mean_coordination_by_window'][i] for r in replicas]);coordination[name]=value;coordination[name+'_error']=error
        coordination={key:float(format(value,'.12g')) if isinstance(value,float) else value for key,value in coordination.items()}
        structure.append(coordination)
        macros['ConfirmCoordLow'+label]=format(coordination['low'],'.3f')
        works={}
        with (folder/'samples.csv').open() as stream:
            for row in csv.DictReader(stream):
                r=int(row['replica']);i=int(row['window'])
                for name,a,b in (('coarse',.2,.4),('left',.2,.3),('right',.3,.4)):
                    if i==grid.index(a):works.setdefault((name,r),[]).append((float(row['energy_'+str(grid.index(b))])-float(row['energy_'+str(i)]))/settings['temperature'])
        work_row=dict(particles=n)
        for name in ('coarse','left','right'):
            value,error=center([stdev(works[name,r]) for r in range(8)]);work_row[name]=value;work_row[name+'_error']=error
        work_row={key:float(format(value,'.12g')) if isinstance(value,float) else value for key,value in work_row.items()}
        work.append(work_row)
        macros['ConfirmWorkCoarse'+label]=format(work_row['coarse'],'.1f')
        for record in sensitivity['summary']['prefixes']:
            if 'interval' in record['refined']:
                interval=record['refined']['interval'];prefix.append(dict(particles=n,time=record['time'],refined=interval['mean'],error=uncertainty(interval)))
        summary.append(dict(particles=n,coarse=old,refined=new,primary_cost=ratio,structural_cost=struct,
                            default_independent_check_passed=independent['passed'],
                            default_independent_mismatches={name:sum(not r[name]['passed'] for r in independent['cases'][0]['replicas']) for name in ('coarse','refined')},
                            coarse_mean_adjacent_overlap=coarse_links,refined_mean_adjacent_overlap=refined_links,
                            minimum_selected_frames=min(selected),maximum_selected_frames=max(selected),
                            mean_coordination=coordination,forward_neighbor_work_standard_deviation=work_row,
                            ideal_pressure=case['ideal_pressure'],sensitivity=sensitivity['summary']))
    for name,rows in [('confirmation-endpoints.csv',endpoints),('confirmation-costs.csv',costs),('confirmation-structure.csv',structure),('confirmation-work.csv',work),('confirmation-prefix.csv',prefix)]:table(GENERATED/name,rows)
    for n in protocol['particle_counts']:
        rows=[row for row in prefix if row['particles']==n]
        if rows:table(GENERATED/f'confirmation-prefix-{n}.csv',rows)
    for name,lines in [('confirmation-results.tex',tex),('confirmation-diagnostics.tex',diag),('confirmation-numerics.tex',numerics),('confirmation-controls.tex',controls)]:
        lines.extend((r'\bottomrule',r'\end{tabular}'));(GENERATED/name).write_text('\n'.join(lines)+'\n')
    max_profile=max(r['maximum_profile_error'] for r in all_errors);max_overlap=max(r['maximum_overlap_error'] for r in all_errors)
    macros['ConfirmIndependentProfileError']=sci(max_profile);macros['ConfirmIndependentOverlapError']=sci(max_overlap)
    macros['ConfirmDefaultMismatches']=str(sum(not r['passed'] for r in all_errors))
    macros['ConfirmDefaultChecks']=str(len(all_errors))
    macros['ConfirmSourceFlowError']=sci(max(r['source_cut_flow']['maximum_absolute_log_flow_imbalance'] for r in all_errors))
    macros['ConfirmIndependentFlowError']=sci(max(r['independent_cut_flow']['maximum_absolute_log_flow_imbalance'] for r in all_errors))
    (GENERATED/'confirmation-numbers.tex').write_text(''.join('\\newcommand{\\'+name+'}{'+value+'}\n' for name,value in macros.items()))
    successes=[s['particles'] for s in summary if s['primary_cost']['paired_bootstrap_interval'][1]<1]
    if len(successes)==3:interpretation='All three primary bootstrap intervals lie below unity in this fixed follow-up. This supports improved observed cost-normalized precision at the tested sizes; it does not establish absolute accuracy or calibrated coverage.'
    elif successes:interpretation='The primary bootstrap interval lies below unity at $N='+', '.join(map(str,successes))+'$. The remaining sizes do not establish the same precision benefit at this uncertainty. The fixed follow-up therefore does not support an unrestricted generalization of the pilot result.'
    else:interpretation='None of the primary bootstrap intervals lies entirely below unity in this fixed follow-up. The pilot precision benefit is not independently established at these durations and replica counts. This outcome does not demonstrate equivalence of the schedules or absolute accuracy of either estimate.'
    (GENERATED/'confirmation-interpretation.tex').write_text(interpretation+'\n')
    evidence=dict(protocol_commit=json.loads((ROOT/'benchmarks/results/fluid-confirmation-32/environment.json').read_text())['protocol_commit'],runtime_commit=protocol['runtime_commit'],inputs=inputs,summary=summary,
                  independent_checks=dict(estimates=len(all_errors),mismatches=sum(not r['passed'] for r in all_errors),maximum_profile_error=max_profile,maximum_overlap_error=max_overlap,maximum_bar_error=max(r['bar_endpoint_error'] for r in all_errors),
                                          maximum_source_cut_log_flow_imbalance=max(r['source_cut_flow']['maximum_absolute_log_flow_imbalance'] for r in all_errors),
                                          maximum_independent_cut_log_flow_imbalance=max(r['independent_cut_flow']['maximum_absolute_log_flow_imbalance'] for r in all_errors)),
                  trajectories=192,observations=61440,macros=macros,interpretation=interpretation,
                  limitations=protocol['scope']+' '+protocol['uncertainty'])
    (ROOT/'paper/confirmation-evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print('Generated confirmation evidence for three sizes, 24 replicas and 192 trajectories')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--historical-snapshot',action='store_true');args=parser.parse_args();generate(args.historical_snapshot)


if __name__=='__main__':main()

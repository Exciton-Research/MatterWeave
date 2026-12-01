#!/usr/bin/env python3
"""Cross-check saved fluid estimates using PyMBAR on identical selected frames."""

import argparse
import csv
import hashlib
import json
import io
import logging
from pathlib import Path
import platform


def observations(folder,k):
    data={}
    with (folder/'samples.csv').open() as stream:
        for row in csv.DictReader(stream):
            key=tuple(int(row[name]) for name in ('timestep_index','replica','window'))
            window=data.setdefault(key,dict(energy=[],kinetic=[],structure=[]))
            window['energy'].append([float(row['energy_'+str(i)]) for i in range(k)])
            for name in ('kinetic','structure'):window[name].append(float(row[name]))
            for name in ('pressure','coordination'):
                if name in row:window.setdefault(name,[]).append(float(row[name]))
    return data


def cut_flow_certificate(reduced,counts,free):
    """Count balance in logs across every ordered cut, without subtracting N."""
    import numpy as np
    from scipy.special import logsumexp
    counts=np.asarray(counts);terms=np.log(counts)[:,None]+np.asarray(free)[:,None]-reduced
    denominator=logsumexp(terms,axis=0);cuts=[]
    for stop in range(1,len(counts)):
        inside_log=logsumexp(terms[:stop],axis=0)-denominator
        outside_log=logsumexp(terms[stop:],axis=0)-denominator
        count=int(counts[:stop].sum());order=np.argsort(inside_log,kind='stable')[::-1]
        incoming=float(logsumexp(inside_log[order[count:]]));outgoing=float(logsumexp(outside_log[order[:count]]))
        cuts.append(dict(after_state=stop-1,log_incoming=incoming,log_outgoing=outgoing,log_flow_imbalance=incoming-outgoing))
    return dict(cuts=cuts,maximum_absolute_log_flow_imbalance=max(abs(row['log_flow_imbalance']) for row in cuts))


def compare(windows,reference,settings,keep=None):
    import numpy as np
    import pymbar
    from pymbar.other_estimators import bar
    n=settings['particles'];temperature=settings['temperature']
    if keep is None:keep=list(range(len(windows)))
    strides=reference['selected_strides']
    selected=[np.asarray(windows[i]['energy'])[::strides[j],keep] for j,i in enumerate(keep)]
    counts=[len(values) for values in selected]
    if counts!=reference['selected_counts']:raise AssertionError('independent selected counts disagree')
    reduced=np.concatenate(selected).T/temperature
    model=pymbar.MBAR(reduced,counts,solver_protocol='robust',relative_tolerance=1e-12,maximum_iterations=10000)
    profile=model.compute_free_energy_differences(compute_uncertainty=False)['Delta_f'][0]*temperature/n
    information=model.compute_overlap()
    spectral_imaginary=float(np.max(abs(np.asarray(information['eigenvalues']).imag)))
    if spectral_imaginary>1e-7:raise AssertionError('independent overlap eigenvalues are not real')
    profile_error=float(np.max(abs(profile-reference['mbar_profile_per_particle'])))
    overlap_error=float(np.max(abs(information['matrix']-reference['overlap']['matrix'])))
    increments=[bar((selected[i][:,i+1]-selected[i][:,i])/temperature,
                    (selected[i+1][:,i]-selected[i+1][:,i+1])/temperature,
                    compute_uncertainty=False,relative_tolerance=1e-12,maximum_iterations=10000)['Delta_f']*temperature/n for i in range(len(keep)-1)]
    bar_value=sum(increments);bar_error=abs(bar_value-reference['bar_per_particle'])
    passed=bool(profile_error<=2e-8 and overlap_error<=1e-7 and bar_error<=2e-8)
    source_free=np.asarray(reference['mbar_profile_per_particle'])*n/temperature
    diagnostics={}
    if not passed:
        for label,options in [('bar_initialized',dict(initialize='BAR')),('reference_initialized',dict(initial_f_k=source_free))]:
            other=pymbar.MBAR(reduced,counts,solver_protocol='robust',relative_tolerance=1e-12,maximum_iterations=10000,**options)
            error=float(np.max(abs(other.f_k*temperature/n-reference['mbar_profile_per_particle'])))
            diagnostics[label]=dict(maximum_profile_error=error,profile_per_particle=(other.f_k*temperature/n).tolist(),
                                    independently_initialized=label=='bar_initialized',
                                    cut_flow=cut_flow_certificate(reduced,counts,other.f_k))
    return dict(endpoint_per_particle=float(profile[-1]),bar_per_particle=float(bar_value),profile_per_particle=profile.tolist(),
                selected_counts=counts,maximum_profile_error=profile_error,maximum_overlap_error=overlap_error,bar_endpoint_error=float(bar_error),
                passed=passed,initialization='zeros',source_cut_flow=cut_flow_certificate(reduced,counts,source_free),
                independent_cut_flow=cut_flow_certificate(reduced,counts,model.f_k),initialization_diagnostics=diagnostics,
                overlap_gap=float(np.real(information['scalar'])),maximum_eigenvalue_imaginary=spectral_imaginary,
                minimum_adjacent_overlap=min(float((information['matrix'][i,i+1]+information['matrix'][i+1,i])/2) for i in range(len(keep)-1)))


def check(folder):
    import numpy as np
    import pymbar
    import scipy
    from scipy import stats
    report=json.loads((folder/'results.json').read_text());settings=report['settings'];k=len(settings['activations'])
    if hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest()!=report['samples_sha256']:raise ValueError('sample digest differs')
    data=observations(folder,k);cases=[]
    for index,case in enumerate(report['cases']):
        replicas=[]
        for reference in case['replicas']:
            replica=reference['replica'];windows=[data[index,replica,i] for i in range(k)]
            result=dict(replica=replica,refined=compare(windows,reference,settings))
            if 'paired_coarse' in reference:
                keep=[i for i,value in enumerate(settings['activations']) if value!=.3]
                result['coarse']=compare(windows,reference['paired_coarse'],settings,keep)
            replicas.append(result)
        summary=dict(dt=case['dt'],replicas=replicas)
        for name,key in [('refined','mbar_per_particle'),('coarse','paired_coarse_mbar')]:
            if name not in replicas[0]:continue
            values=np.asarray([r[name]['endpoint_per_particle'] for r in replicas]);bounds=stats.t.interval(.95,len(values)-1,loc=values.mean(),scale=stats.sem(values))
            saved=case[key];error=max(abs(float(bounds[0])-saved['lower']),abs(float(bounds[1])-saved['upper']),abs(float(values.mean())-saved['mean']))
            summary[name+'_replica_interval']=dict(mean=float(values.mean()),lower=float(bounds[0]),upper=float(bounds[1]),maximum_saved_difference=error,passed=error<=2e-8)
        cases.append(summary)
    library=Path(pymbar.__file__).resolve().parent
    return dict(dataset=str(folder),results_sha256=hashlib.sha256((folder/'results.json').read_bytes()).hexdigest(),
                samples_sha256=report['samples_sha256'],settings=settings,cases=cases,
                environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pymbar=pymbar.__version__,
                                 pymbar_source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(library.glob('*.py'))}),
                program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                solver=dict(protocol='robust',relative_tolerance=1e-12,maximum_iterations=10000),
                tolerances=dict(profile_and_bar_per_particle=2e-8,overlap=1e-7,replica_interval=2e-8),
                passed=all(r[name]['passed'] for case in cases for r in case['replicas'] for name in ('refined','coarse') if name in r) and all(case[key]['passed'] for case in cases for key in ('refined_replica_interval','coarse_replica_interval') if key in case),
                interpretation='Identical selected configurations, energy columns and state counts. Fixed tolerances are retained. Initialization discrepancies are saved, including BAR and reference-initialized diagnostics; reference initialization is not independent confirmation. Cut-flow balance in logs diagnoses weakly connected offsets. Numerical agreement does not establish equilibration, coverage or absolute physical accuracy.',
                references=['https://pymbar.readthedocs.io/en/4.0.3/mbar.html','https://pymbar.readthedocs.io/en/4.0.3/other_estimators.html'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--record-mismatches',action='store_true');args=parser.parse_args()
    messages=io.StringIO();handler=logging.StreamHandler(messages);handler.setLevel(logging.WARNING);logger=logging.getLogger('pymbar');logger.addHandler(handler)
    try:report=check(args.data)
    finally:logger.removeHandler(handler)
    report['solver_messages']=messages.getvalue()
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,indent=2)+'\n')
    cases=[entry for case in report['cases'] for replica in case['replicas'] for name,entry in replica.items() if name!='replica']
    print(json.dumps(dict(passed=report['passed'],estimates=len(cases),mismatches=sum(not c['passed'] for c in cases),maximum_profile_error=max(c['maximum_profile_error'] for c in cases),maximum_overlap_error=max(c['maximum_overlap_error'] for c in cases),maximum_bar_error=max(c['bar_endpoint_error'] for c in cases))))
    if not report['passed'] and not args.record_mismatches:raise SystemExit(1)


if __name__=='__main__':main()

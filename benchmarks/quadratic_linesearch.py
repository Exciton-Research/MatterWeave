"""Safeguarded quadratic interpolation versus source endpoints and closed roots."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,State,ParticleSprings,MinimizationSettings,minimize
from benchmarks.projected_minimization import compare,independent
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source
from tests.test_intrinsic_torque import fixture


def audits(args):
    from benchmarks.chunk_correlations import source_rows
    records=[]
    for method,(name,stiffness,move,ftol) in product(('cg','sd'),(('absolute-force-floor',1.,1e-20,1e-30),('squared-slope-overflow',1e308,1.,1e-12))):
        reference=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((8.,)*3));start=replace(reference,positions=((move,0.,0.),));root=args.out/('audit-'+method+'-'+name);root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',reference);commands=['units lj','atom_style atomic','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',f'fix spring all spring/self {stiffness:.17g}','fix_modify spring energy yes',f'displace_atoms all move {move:.17g} 0 0 units box','min_style '+method,'min_modify dmax 10 line quadratic','thermo_style custom step pe fnorm','thermo_modify norm no format float %.17g',f'minimize 0 {ftol:.17g} 1 20']
        try:
            rows=run_source(args,root,commands,3)
        except RuntimeError:
            screen=(root/'screen.txt').read_text()
            if name!='squared-slope-overflow' or 'ERROR: Lost atoms:' not in screen:raise
            rows=source_rows(screen,3)
        spring=ParticleSprings.from_state(reference,stiffness=stiffness);native=minimize(start,(spring,),MinimizationSettings(method=method,line_search='quadratic',ftol=ftol,dmax=10.,maxiter=1,maxeval=20));screen=(root/'screen.txt').read_text();criterion=next((line.split('=',1)[1].strip() for line in screen.splitlines() if 'Stopping criterion =' in line),'lost atoms after nonfinite source search')
        if not native.converged or native.state.positions!=reference.positions or criterion=='force tolerance':raise AssertionError('source quadratic arithmetic/absolute-floor audit')
        (root/'native.json').write_text(json.dumps(dict(positions=native.state.positions,force_norm=native.force_norm,energy=native.evaluation.energy,iterations=native.iterations,evaluations=native.evaluations,reason=native.reason),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');records.append(dict(case=root.name,source_stopping_criterion=criterion,native_minimum_reached=True))
    return records


def protocol_continuation(args):
    from matterweave.native import potential_spec
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    from tests.test_projected_minimization import system
    reference,start,spring=system();path=args.out/'deleted-source.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',steps=0,minimize=dict(method='sd',norm='inf',line_search='quadratic',ftol=1e-9)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol-continuation.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('quadratic protocol tail length')
    for a,b in zip(after,frames[3:]):
        for field in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('quadratic protocol pressure')
    return [dict(case='deleted-source-quadratic-minimization',frames=len(frames),resumed_frames=len(after),exact_restart=True)]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    def reference(geometry):
        state=replace(fixture(),cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':state=replace(state,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(state.positions)))
        return state
    for method,norm,geometry,group,kind,variant,stiffness in product(('cg','sd'),('two','max','inf'),('orthogonal','skew','unwrapped'),('all','half','empty'),('freeze','average','line','plane'),range(3),(.2,1.5,5.)):
        state=reference(geometry);ids=state.ids if group=='all' else (state.ids[::2] if group=='half' else ());records.append(compare(args,f'minimum-{method}-{norm}-{geometry}-{group}-{kind}-{variant}-{stiffness}',state,kind,variant,ids,stiffness,method=method,norm=norm,line_search='quadratic'))
    for method,norm,geometry,group,variant in product(('cg','sd'),('two','max','inf'),('orthogonal','skew','unwrapped'),('all','half','empty'),range(3)):
        state=reference(geometry);ids=state.ids if group=='all' else (state.ids[::2] if group=='half' else ());records.append(compare(args,f'minimum-heterogeneous-{method}-{norm}-{geometry}-{group}-{variant}',state,'average',variant,ids,1.,True,method=method,norm=norm,line_search='quadratic'))
    checks=independent(line_search='quadratic')
    for method in ('cg','sd'):
        reference_state=State((0,),(1.,),((0.,)*3,),((0.,)*3,));start=replace(reference_state,positions=((1.,0.,0.),));spring=ParticleSprings.from_state(reference_state,stiffness=5.);result=minimize(start,(spring,),MinimizationSettings(method=method,line_search='quadratic',dmax=10.,maxiter=1,ftol=1e-12))
        if not result.converged or result.state.positions!=reference_state.positions or result.evaluations!=3:raise AssertionError('closed single-line spring root')
        checks.append(dict(case='closed-single-line-root-'+method,positions=result.state.positions,evaluations=result.evaluations))
    source_audits=audits(args);continuations=protocol_continuation(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=source_audits,independent=checks,native_continuations=continuations);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_final_frames=sum(r['frames'] for r in records),source_reported_states=sum(r['source_reported_states'] for r in records),source_audits=len(source_audits),independent=len(checks),exact_continuations=len(continuations))),flush=True)


if __name__=='__main__':main()

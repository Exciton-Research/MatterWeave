"""Selected min_modify-style force norms against source and closed metrics."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import hypot
from pathlib import Path
import platform

import numpy as np

from matterweave import State,Cell,UniformField,MinimizationSettings,minimize
from benchmarks.projected_minimization import compare
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source
from tests.test_intrinsic_torque import fixture


def audits(args):
    records=[]
    for method,norm,(name,force,ftol) in product(('cg','sd'),('max','inf'),(('square-overflow',1e200,2e200),('square-underflow',1e-200,2e-200),('threshold-equality',1.,1.))):
        state=State((0,),(1.,),((1.,1.,1.),),((0.,)*3,),Cell((8.,)*3));root=args.out/('audit-'+method+'-'+norm+'-'+name);root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',state);commands=['units lj','atom_style atomic','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *',f'fix drive all addforce {force:.17g} 0 0','fix_modify drive energy yes','min_style '+method,'min_modify norm '+norm,'thermo_style custom step pe fnorm','thermo_modify norm no format float %.17g',f'minimize 0 {ftol:.17g} 1 10'];rows=run_source(args,root,commands,3);native=minimize(state,(UniformField(force=(force,0.,0.)),),MinimizationSettings(method=method,norm=norm,ftol=ftol,maxiter=1,maxeval=10));screen=(root/'screen.txt').read_text();criterion=next(line.split('=',1)[1].strip() for line in screen.splitlines() if 'Stopping criterion =' in line)
        if not native.converged or native.iterations or native.force_norm!=force or criterion=='force tolerance':raise AssertionError('source norm arithmetic/equality audit')
        (root/'native.json').write_text(json.dumps(dict(force_norm=native.force_norm,iterations=native.iterations,reason=native.reason,positions=native.state.positions),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');records.append(dict(case=root.name,source_stopping_criterion=criterion,native_initial_convergence=True))
    return records


def independent():
    from random import Random
    from decimal import Decimal,localcontext
    rng=Random(99);records=[]
    for index in range(36):
        count=1+index%8;state=State(tuple(range(count)),(1.,)*count,((0.,)*3,)*count,((0.,)*3,)*count);forces=tuple(tuple(rng.uniform(-3.,3.) for k in range(3)) for i in state.ids);terms=tuple(UniformField(force=row,particles=(pid,)) for pid,row in zip(state.ids,forces));norm=('two','max','inf')[index%3]
        with localcontext() as context:
            context.prec=100;D=Decimal;expected=float(sum(D(v)**2 for row in forces for v in row).sqrt()) if norm=='two' else float(max(sum(D(v)**2 for v in row).sqrt() for row in forces)) if norm=='max' else max(abs(v) for row in forces for v in row)
        result=minimize(state,terms,MinimizationSettings(norm=norm,ftol=0.,maxiter=0));error=abs(result.force_norm-expected)
        if error>4*np.spacing(max(1.,expected)):raise AssertionError('100-digit selected force norm')
        records.append(dict(case='100-digit-force-norm',index=index,norm=norm,absolute_error=error))
    state=State((0,1),(1.,3.),((0.,)*3,)*2,((0.,)*3,)*2);terms=(UniformField(force=(3.,4.,0.),particles=(0,)),UniformField(force=(1.,2.,2.),particles=(1,)))
    for norm,expected in (('two',hypot(5.,3.)),('max',5.),('inf',4.)):
        result=minimize(state,terms,MinimizationSettings(norm=norm,ftol=0.,maxiter=0))
        if result.force_norm!=expected:raise AssertionError('closed selected norms')
        records.append(dict(case='closed-norm-'+norm,force_norm=result.force_norm))
    return records


def protocol_continuation(args):
    from matterweave.native import potential_spec
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    from tests.test_projected_minimization import system
    reference,start,spring=system();path=args.out/'deleted-source.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',steps=0,minimize=dict(method='sd',norm='max',ftol=1e-9)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol-continuation.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('selected-norm protocol tail length')
    for a,b in zip(after,frames[3:]):
        for field in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('selected-norm protocol pressure')
    return [dict(case='deleted-source-selected-norm-minimization',frames=len(frames),resumed_frames=len(after),exact_restart=True)]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    def reference(geometry):
        state=replace(fixture(),cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':state=replace(state,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(state.positions)))
        return state
    for method,norm,geometry,group,kind,variant,stiffness in product(('cg','sd'),('max','inf'),('orthogonal','skew','unwrapped'),('all','half','empty'),('freeze','average','line','plane'),range(3),(.2,1.5,5.)):
        state=reference(geometry);ids=state.ids if group=='all' else (state.ids[::2] if group=='half' else ());records.append(compare(args,f'minimum-{method}-{norm}-{geometry}-{group}-{kind}-{variant}-{stiffness}',state,kind,variant,ids,stiffness,method=method,norm=norm))
    for method,norm,geometry,group,variant in product(('cg','sd'),('max','inf'),('orthogonal','skew','unwrapped'),('all','half','empty'),range(3)):
        state=reference(geometry);ids=state.ids if group=='all' else (state.ids[::2] if group=='half' else ());records.append(compare(args,f'minimum-heterogeneous-{method}-{norm}-{geometry}-{group}-{variant}',state,'average',variant,ids,1.,True,method=method,norm=norm))
    checks=independent();source_audits=audits(args);continuations=protocol_continuation(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=source_audits,independent=checks,native_continuations=continuations);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_final_frames=sum(r['frames'] for r in records),source_reported_states=sum(r['source_reported_states'] for r in records),source_audits=len(source_audits),independent=len(checks),exact_continuations=len(continuations))),flush=True)


if __name__=='__main__':main()

"""Steepest-descent minimization against source endpoints and analytic wells."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,State,ParticleSprings,MinimizationSettings,minimize
from benchmarks.projected_minimization import compare,independent
from tests.test_intrinsic_torque import fixture



def protocol_continuation(args):
    from matterweave import AverageForce
    from matterweave.native import potential_spec
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    from tests.test_projected_minimization import system
    reference,start,spring=system();terms=(spring,AverageForce((0.,None,0.),particles=(0,2)));path=args.out/'deleted-source.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(p) for p in terms],dt=.0001,stages=[dict(name='relax',steps=0,minimize=dict(method='sd',ftol=1e-9)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol-continuation.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('steepest descent protocol tail length')
    for a,b in zip(after,frames[3:]):
        for field in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('exact SD protocol pressure continuation')
    return [dict(case='deleted-source-sd-relaxation-and-dynamics',frames=len(frames),resumed_frames=len(after),exact_restart=True)]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    def reference(geometry):
        s=replace(fixture(),cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for geometry,group,kind,variant,stiffness in product(('orthogonal','skew','unwrapped'),('all','half','empty'),('freeze','average','line','plane'),range(3),(.2,1.5,5.)):
        ref=reference(geometry);ids=ref.ids if group=='all' else (ref.ids[::2] if group=='half' else ());records.append(compare(args,f'minimum-{geometry}-{group}-{kind}-{variant}-{stiffness}',ref,kind,variant,ids,stiffness,method='sd'))
    for geometry,group,variant in product(('orthogonal','skew','unwrapped'),('all','half','empty'),range(3)):
        ref=reference(geometry);ids=ref.ids if group=='all' else (ref.ids[::2] if group=='half' else ());records.append(compare(args,f'minimum-heterogeneous-{geometry}-{group}-{variant}',ref,'average',variant,ids,1.,True,method='sd'))
    checks=independent('sd');reference=State((0,),(1.,),((0.,)*3,),((0.,)*3,));start=replace(reference,positions=((1.,1.,0.),));terms=(ParticleSprings.from_state(reference,stiffness=1.,direction='x'),ParticleSprings.from_state(reference,stiffness=3.,direction='y'));steps=[]
    for n,expected in ((1,(.75,.25,0.)),(2,(.375,-.125,0.))):
        r=minimize(start,terms,MinimizationSettings(method='sd',ftol=0.,maxiter=n,dmax=10.));error=max(abs(a-b) for a,b in zip(r.state.positions[0],expected))
        if r.iterations!=n or error>5e-16:raise AssertionError('closed anisotropic steepest-descent steps')
        steps.append(dict(iterations=n,positions=r.state.positions,energy=r.evaluation.energy,max_absolute_error=error))
    checks.append(dict(case='closed-two-step-anisotropic-descent',steps=steps));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',method='sd',source_controls=records,independent=checks,native_continuations=protocol_continuation(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_final_frames=sum(r['frames'] for r in records),source_reported_states=sum(r['source_reported_states'] for r in records),independent=len(checks),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

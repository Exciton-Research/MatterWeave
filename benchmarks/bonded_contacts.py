"""Independent bonded/contact sums and exact contact-phase continuation."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,TypedBonds,NoseHoover,IsotropicNPT,Langevin,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.native import potential_spec
from tests.test_bonded_contacts import system,contact,bonded_models
from tests.test_mdr import pair as mdr_pair,model as mdr_model


def continuation(path,frames):
    mid=(len(frames)-1)//2;save_checkpoint(path,frames[mid]);actual=list(restart(path,steps=len(frames)-1-mid,pressure=True))
    if len(actual)!=len(frames)-mid:raise AssertionError('bonded/contact continuation count')
    for a,b in zip(actual,frames[mid:]):
        for name in ('positions','velocities','forces','radii','angular_velocities','torques'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if (a.contact_history!=b.contact_history or a.pressure_tensor!=b.pressure_tensor or
                a.potential_energy!=b.potential_energy or a.extended_energy!=b.extended_energy or a.settings.cell!=b.settings.cell):
            raise AssertionError('bonded/contact continuation memory, energy or cell')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for number,p in enumerate(bonded_models()):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            s=system();c=contact();name=f'{number:02d}-{type(p).__name__}-{bath}'
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,radii=s.radii,
                contact_history=s.contact_history,potentials=(c,p),dt=.0002,steps=8,pressure=True,**control))
            errors=np.zeros(3)
            for f in frames:
                state=replace(s,positions=f.positions,velocities=f.velocities,radii=f.radii,angular_velocities=f.angular_velocities,
                    cell=f.settings.cell or Cell(f.settings.box),contact_history=f.contact_history)
                history=evaluate(state,(c,),virial=True)
                elastic=evaluate(replace(state,contact_history=()),(p,),virial=True)
                combined=evaluate(state,(c,p),virial=True)
                forces=np.asarray(history.forces)+elastic.forces
                if bath!='langevin' and np.max(abs(f.forces-np.asarray(combined.forces)))>2e-13:
                    raise AssertionError(('completed physical frame force',name))
                errors=np.maximum(errors,[abs(f.potential_energy-history.energy-elastic.energy),np.max(abs(np.asarray(combined.forces)-forces)),
                    np.max(abs(np.asarray(f.integration_virial)-np.asarray(history.virial)-elastic.virial))])
            if max(errors)>2e-13:raise AssertionError((name,errors))
            continuation(args.out/(name+'.npz'),frames)
            records.append(dict(case=name,frames=len(frames),model=potential_spec(p),exact_restart=True,
                max_additive_energy=float(errors[0]),max_additive_force=float(errors[1]),max_additive_virial=float(errors[2])))
    mdr=[]
    for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
            ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
        s=mdr_pair();p=TypedBonds(((0,1,1),),((1,.2,.9),));name='mdr-typed-bond-'+bath
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,
            potentials=(mdr_model(),p),dt=.0002,steps=8,pressure=True,**control))
        continuation(args.out/(name+'.npz'),frames)
        mdr.append(dict(case=name,frames=len(frames),exact_restart=True,final_memory_rows=len(frames[-1].contact_history)))
    result=dict(python=platform.python_version(),additive_controls=records,mdr_controls=mdr,exact_continuations=len(records)+len(mdr))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,additive_controls=len(records),mdr_controls=len(mdr),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

"""Periodic charge updates against source Nevery dynamics and exact restarts."""

import argparse
from dataclasses import replace
import json
from math import sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (ScheduledCharges,State,Cell,NoseHoover,TriclinicNPT,evaluate,velocity_verlet)
from matterweave.array_md import periodic_md
from benchmarks.charge_dynamics import continuation
from benchmarks.charge_equilibration import model,lammps_commands,self_energy
from benchmarks.native_physics import reference


def compare(args,method,every,selected):
    name=method+'-'+str(every)+('-selected' if selected else '-all');root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=State(range(4),(1.,2.,1.,2.),((2.,2.,2.),(3.5,2.2,2.1),(2.4,3.8,2.3),(4.1,4.,2.5)),
        ((.1,.02,.03),(-.2,.01,.01),(.03,-.07,.02),(-.02,.04,-.03)),Cell((10.,11.,12.)),
        types=(1,2,1,2),charges=(.01,-.01,.2,-.2))
    parent=model(method)
    if selected:parent=replace(parent,particles=(0,1))
    p=ScheduledCharges(parent,every)
    commands=lammps_commands(root,s,parent)
    commands=[line.replace('qeq/'+method+' 1 ','qeq/'+method+' '+str(every)+' ') for line in commands]
    if selected:
        commands=['group active id 1 2']+[line.replace('fix charges all ','fix charges active ') for line in commands]
    rows,atoms=reference(root,args.lmp,s,{},commands,.001,20,charges=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=[p],dt=.001,steps=20,pressure=True))
    errors=np.zeros(6);jumps=[]
    for f,t,a in zip(frames,rows,atoms):
        errors=np.maximum(errors,[np.max(abs(f.charges-a[:,10])),np.max(abs(f.positions-a[:,1:4])),
            np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-t[1]-self_energy(s.types,a[:,10])),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
        if f.step:
            before=frames[f.step-1]
            if f.step%every:np.testing.assert_array_equal(f.charges,before.charges)
            else:
                snapshot=replace(s,positions=f.positions,charges=before.charges)
                jump=f.potential_energy-parent.evaluate_equilibrated(snapshot).energy
                if jump>2e-13:raise AssertionError('equilibrium update increased fixed-geometry energy')
                jumps.append(dict(step=f.step,energy_change=jump))
    if max(errors)>2e-10:raise AssertionError(('source scheduled charges',name,errors))
    for mid in (2,5):continuation(root/('phase-'+str(mid)+'.npz'),frames[mid-2:mid+3])
    ensembles=[]
    for kind,geometry in (('point',{}),('sphere',dict(radii=(.3,.4,.3,.4),angular_velocities=((.1,.2,.3),)*4)),
            ('body',dict(semiaxes=((.3,.4,.5),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=TriclinicNPT(.1,.001,.3,1.)))):
            series=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                potentials=[p],dt=.001,steps=8,pressure=True,**geometry,**control))
            continuation(root/(kind+'-'+bath+'.npz'),series)
            ensembles.append(dict(kind=kind,bath=bath,frames=len(series),exact_restart=True))
    record=dict(case=name,every=every,selected=selected,frames=len(frames),
        **dict(zip(('max_charge','max_position','max_velocity','max_force','max_energy','max_pressure'),map(float,errors))),
        energy_changes_at_updates=jumps,exact_checkpoint_steps=(2,5),ensemble_continuations=ensembles)
    print(json.dumps(record),flush=True);return record


def analytic(args):
    state=State((0,1),(1.,2.),((2.,2.,2.),(4.,2.1,2.)),((.1,.02,.03),(-.2,.01,.01)),
        Cell((8.,9.,10.)),types=(1,2),charges=(.1,-.1))
    p=ScheduledCharges(model('point'),3);error=0.;held=0
    for s,result in velocity_verlet(state,[p],.001,12):
        if s.step%3==0:
            r=sqrt(sum(x*x for x in s.displacement(0,1)))
            error=max(error,abs(s.charges[0]-2/(135-2/r)))
        else:
            if s.charges!=previous:raise AssertionError('analytic dimer held charges')
            held+=1
        previous=s.charges
    if error>1e-15:raise AssertionError('analytic scheduled dimer')
    return dict(max_charge_error=error,held_frames=held,frames=13)


def protocol(args):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'protocol';root.mkdir(exist_ok=True)
    (root/'params').write_text('1 3 25 1\n2 7 28 1.2\n');(root/'gauss').write_text('1 .224\n2 .5434\n')
    data=dict(version=1,positions=((2.,2.,2.),(4.,2.1,2.)),velocities=((.1,.02,.03),(-.2,.01,.01)),
        types=(1,2),masses=(1.,2.),charges=(.1,-.1),box=(26.,)*3,dt=.001,
        potentials=[dict(style='scheduled_charges',every=4,model=dict(style='qtpie',file='params',
            gaussian_file='gauss',cutoff=8.,field=(.1,-.03,.02)))],
        stages=[dict(name='first',steps=5),dict(name='warm',steps=4,nvt=dict(temperature=.1,tdamp=.3))])
    path=root/'run.json';path.write_text(json.dumps(data,indent=2)+'\n');run=read_run(path)
    # This expanded input is independently executable after original files
    # are removed, and keeps all stage-local ramp/global charge clocks.
    (root/'embedded-run.json').write_text(json.dumps(run.protocol,indent=2)+'\n')
    frames=list(run_protocol(run,pressure=True));checks=[]
    for a,b in zip(frames[1:],frames):
        if a.step%4:np.testing.assert_array_equal(a.charges,b.charges)
    for mid in (3,5,8):
        saved=root/('step-'+str(mid)+'.npz');save_checkpoint(saved,frames[mid])
        actual=list(restart(saved,steps=None,pressure=True))
        if len(actual)!=len(frames)-mid:raise AssertionError('protocol continuation length')
        for a,b in zip(actual,frames[mid:]):
            for name in ('positions','velocities','charges','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
            if a.extended_energy!=b.extended_energy:raise AssertionError('protocol thermal accounting')
        checks.append(dict(frame_index=mid,global_step=frames[mid].step,exact_restart=True))
    return dict(frames=len(frames),update_steps=(0,4,8),continuations=checks)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    comparisons=[compare(args,method,every,False) for method in ('point','shielded') for every in (1,2,5)]
    comparisons+=[compare(args,method,3,True) for method in ('point','shielded')]
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,
        analytic=analytic(args),protocol=protocol(args),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial QEQ/INTERLAYER',
        conventions='Complete native charge energy with equilibrium updates at steps divisible by every, '
        'and exactly retained charges otherwise. Source Nevery uses the same global step schedule. '
        'Atomic self energies are added explicitly to source pair energies. Point coupling is one; '
        'shielded coupling is 14.4 with seventh-order taper and separate source molecule IDs. '
        'Native held-charge forces retain the parent complete energy at current geometry. '
        'Charge-relaxation energy changes are explicit and the total Hamiltonian need not be conserved '
        'across updates. NVT/NPT extended energy remains thermal/barostat accounting with those jumps. '
        'Protocol temperature/pressure ramps retain local clocks; charge schedules retain global phase.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""GRO fixed fields, unchanged-source snapshots and independent decimal checks."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext,ROUND_HALF_EVEN
from itertools import product
import json
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import GROWriter,read_gro,iter_gro,write_gro,State,Cell,Morse,evaluate,ParticleSprings,iter_lammps_dump
from matterweave.array_md import periodic_md
from benchmarks.extxyz_import import compare as source_import,analytic
from benchmarks.extxyz_export import motion
from benchmarks.mdr import continuation
from tests.test_projected_minimization import system


NAMES={1:'C',2:'H'}
MASSES=(('C',12.),('H',1.))


def field(value,scale,precision,width):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;scaled=float(D.from_float(float(value))/D.from_float(float(scale)));number=D.from_float(scaled).quantize(D(10)**-precision,rounding=ROUND_HALF_EVEN);return format(number,'f').rjust(width)


def scaled(value,scale,precision,width):
    with localcontext() as ctx:
        ctx.prec=100;return float(Decimal.from_float(float(field(value,scale,precision,width).strip()))*Decimal.from_float(float(scale)))


def verify(path,states,precision,length_scale,velocity_scale,velocities=True):
    decoded=list(iter_gro(path,mass_by_name=MASSES,length_scale=length_scale,velocity_scale=velocity_scale));lines=path.read_text().splitlines();offset=0;max_position=max_velocity=max_energy=max_cell=0.;width=precision+5
    if len(decoded)!=len(states):raise AssertionError('GRO decoded frame count')
    for data,state in zip(decoded,states):
        count=len(state.ids)
        if int(lines[offset+1])!=count or data.names!=tuple(NAMES[t] for t in state.types):raise AssertionError('GRO independent count/name rows')
        for i,(position,velocity,label) in enumerate(zip(state.positions,state.velocities,state.types)):
            expected='    1UNK  '+NAMES[label].rjust(5)+str((i+1)%100000).rjust(5)+''.join(field(v,length_scale,precision,width) for v in position)
            if velocities:expected+=''.join(field(v,velocity_scale,precision+1,width) for v in velocity)
            if lines[offset+2+i]!=expected:raise AssertionError(('100-digit literal GRO fields',lines[offset+2+i],expected))
        wanted_p=tuple(tuple(scaled(v,length_scale,precision,width) for v in row) for row in state.positions);wanted_v=tuple(tuple(scaled(v,velocity_scale,precision+1,width) for v in row) for row in state.velocities) if velocities else ((0.,)*3,)*count
        if data.state.positions!=wanted_p or data.state.velocities!=wanted_v:raise AssertionError('GRO independent scaled coordinate/velocity reconstruction')
        cell_error=float(np.max(abs(np.asarray(data.state.cell.vectors)-state.cell.vectors)));max_cell=max(max_cell,cell_error)
        if cell_error>4e-15:raise AssertionError('GRO restricted box/scaled floating-point reconstruction')
        max_position=max(max_position,float(np.max(abs(np.asarray(data.state.positions)-state.positions))));max_velocity=max(max_velocity,float(np.max(abs(np.asarray(data.state.velocities)-state.velocities)))) if velocities else max_velocity;energy,force=analytic(data.state);result=evaluate(data.state,[Morse(depth=.4,alpha=1.3,length=1.1,cutoff=1.8)]);max_energy=max(max_energy,abs(energy-result.energy),float(np.max(abs(force-result.forces))));offset+=count+3
        if data.state.step!=0 or data.state.radii is not None or data.state.semiaxes is not None or any(data.state.charges):raise AssertionError('GRO import remains a fresh center/velocity point state')
    if max_position>.5*10**-precision*length_scale+3e-14 or max_velocity>.5*10**(-precision-1)*velocity_scale+3e-14 or max_energy>2e-12:raise AssertionError('GRO quantization bounds and independent Morse physics')
    return dict(max_cell_roundoff=max_cell,max_position_quantization=max_position,max_velocity_quantization=max_velocity,max_independent_morse_error=max_energy,decimal_fields_exact=True)


def source_controls(args):
    records=[]
    for tag,cell in (('orthogonal',Cell((4.,5.,6.))),('tilted',Cell((4.,5.,6.),(.6,-.4,.3))),('partial',Cell((4.,5.,6.),(.6,-.4,.3),(True,False,True))),('open',Cell((4.,5.,6.),periodic=(False,)*3))):
        source_import(args,tag,cell,save_screen=True);root=args.out/tag;raw=[replace(data.state,cell=cell) for data in iter_lammps_dump(root/'raw.dump')]
        for precision,scale,velocities,subset in product((3,9),(1.,10.),(False,True),(False,True)):
            states=[]
            for state in raw:
                if subset:
                    indices=(0,2);state=replace(state,ids=tuple(state.ids[i] for i in indices),masses=tuple(state.masses[i] for i in indices),types=tuple(state.types[i] for i in indices),charges=tuple(state.charges[i] for i in indices),positions=tuple(state.positions[i] for i in indices),velocities=tuple(state.velocities[i] for i in indices))
                states.append(state)
            name='gro-'+str(precision)+'-'+str(scale)+'-'+str(int(velocities))+'-'+str(int(subset));path=root/(name+'.gro');write_gro(path,states,type_names=NAMES,precision=precision,length_scale=scale,velocity_scale=scale,velocities=velocities);record=dict(case=tag+'-'+name,frames=len(states),source_snapshot_conversion=True,**verify(path,states,precision,scale,scale,velocities));records.append(record);print(json.dumps(record),flush=True)
    return records


def native_controls(args):
    from matterweave import NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
    from benchmarks.extxyz_export import snapshot
    baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93))),('axis',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('iso',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    records=[]
    for shape,(tag,options) in product(('point','sphere','body','mixed'),baths):
        reference,state,spring=system(shape);frames=motion(state,[spring],options);root=args.out/(shape+'-'+tag);root.mkdir(parents=True,exist_ok=True);path=root/'native.gro';write_gro(path,frames,type_names=NAMES,precision=12,length_scale=10.,velocity_scale=.1);check=verify(path,[snapshot(f) for f in frames],12,10.,.1);continuation(root/'original-physical.npz',frames,mid=4);loaded=read_gro(path,mass_by_name=MASSES,length_scale=10.,velocity_scale=.1,periodic=(True,)*3).state;loaded=replace(loaded,ids=tuple(range(len(loaded.ids))));model=ParticleSprings.from_state(replace(loaded,positions=tuple((x+.01,y-.02,z+.03) for x,y,z in loaded.positions)),stiffness=.7);fresh=list(periodic_md(loaded.positions,loaded.velocities,loaded.cell,masses=loaded.masses,potentials=[model],dt=.001,steps=8,pressure=True));continuation(root/'fresh-point-import.npz',fresh,mid=4);record=dict(case=root.name,frames=len(frames),original_physical_checkpoint_exact=True,fresh_import_checkpoint_exact=True,**check);records.append(record)
    return records


def literal_controls(args):
    records=[];rng=Random(9453)
    for index in range(32):
        count=2+index%7;precision=(1,3,6,12)[index%4];scale=(1.,10.)[index%2];positions=tuple(tuple(rng.uniform(-99.,999.) for _ in range(3)) for _ in range(count));velocities=tuple(tuple(rng.uniform(-9.,99.) for _ in range(3)) for _ in range(count));state=State(range(count),(1.,)*count,positions,velocities,Cell((2000.,)*3),types=tuple(1+i%2 for i in range(count)));path=args.out/('literal-'+str(index)+'.gro');write_gro(path,[state],type_names=NAMES,precision=precision,length_scale=scale,velocity_scale=scale);record=dict(case='literal-'+str(index),atoms=count,precision=precision,**verify(path,[state],precision,scale,scale));records.append(record)
    count=100001;state=State(range(count),(1.,)*count,((0.,)*3,)*count,((0.,)*3,)*count,Cell((8.,)*3));path=args.out/'wrapped-serials.gro';write_gro(path,[state]);loaded=read_gro(path,mass_by_name=(('1',1.),));
    if loaded.state.ids[-1]!=count or loaded.serials[99998:]!=(99999,0,1) or len(set(loaded.state.ids))!=count:raise AssertionError('GRO five-column labels wrap without merging native owners')
    records.append(dict(case='wrapped-serials',atoms=count,bytes=path.stat().st_size,wrapped_labels_retained=True,distinct_native_row_owners=True));return records


def imported_workflow(args):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'deleted-source-protocol';root.mkdir(parents=True,exist_ok=True);state=State((0,1),(12.,1.),((1.,2.,3.),(2.1,2.,3.)),((.1,0.,0.),(-.1,0.,0.)),Cell((8.,)*3),types=(1,2));path=root/'initial.gro';write_gro(path,[state],type_names=NAMES,precision=12);(root/'archived.gro').write_bytes(path.read_bytes());source=root/'input.json';payload=json.dumps(dict(version=1,system=dict(file=path.name,format='gro',mass_by_name=MASSES,periodic=[True]*3),potentials=[dict(style='morse',depth=.4,alpha=1.3,length=1.1,cutoff=1.8)],dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002)]),indent=2)+'\n';source.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'protocol.npz';save_checkpoint(saved,frames[3]);tail=list(restart(saved,steps=None,pressure=True))
    if len(tail)!=len(frames[3:]):raise AssertionError('GRO deleted-input protocol length')
    for a,b in zip(tail,frames[3:]):
        for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('GRO deleted-input protocol pressure')
    return dict(case=root.name,frames=len(frames),deleted_sources=True,exact_checkpoint=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=source_controls(args);native=native_controls(args);checks=literal_controls(args);workflow=imported_workflow(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',format_reference='https://manual.gromacs.org/current/reference-manual/file-formats.html#gro',source_snapshot_controls=source,native_controls=native,independent_literal_controls=checks,imported_workflow=workflow);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(r['frames'] for r in source),native_controls=len(native),native_frames=sum(r['frames'] for r in native),independent_literal_controls=len(checks),exact_checkpoints=2*len(native)+1)),flush=True)


if __name__=='__main__':main()

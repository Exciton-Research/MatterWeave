"""Source chunk reductions, one-sample means and per-owner spreading."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import fsum,ulp
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,chunk_reduce,spread_chunk_values
from matterweave.velocity_initialization import _position
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system


def group_command(name,s,ids):
    chosen=s.ids if ids is None else ids
    return 'group '+name+' id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group '+name+' empty'


def compare(args,label,s,labels,*,mode='sum',kind='vector',ids=None,receivers='same',dimension=3,audit=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);nchunk=max(labels);chunks=tuple(range(1,nchunk+1));receive_ids=ids if receivers=='same' else None if receivers=='all' else s.ids[1::2]
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group_command('selected',s,ids),group_command('receiving',s,receive_ids)]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += ['variable labels atom '+'+'.join(f'{value}*(id=={i})' for i,value in enumerate(labels,1)),f'compute labels all chunk/atom v_labels compress no limit {nchunk} exact','compute counts selected property/chunk labels count'];scalar=kind!='vector';columns=1 if scalar else 3
    if audit in ('min-cap','max-cap'):
        sign=1. if audit=='min-cap' else -1.;data=tuple(sign*(i+1)*1e100 for i in range(len(s.ids)));expressions=[f'{sign}*1e100*id']
    elif audit=='sum-overflow':data=(1e308,1e308,-1e308,0.);expressions=['1e308*(id==1)+1e308*(id==2)-1e308*(id==3)']
    elif audit=='mean-overflow':data=(1e308,)*len(s.ids);expressions=['1e308']
    elif kind=='boolean':data=tuple(i in (1,2) for i in range(len(s.ids)));expressions=['(id==2)||(id==3)']
    elif scalar:data=tuple(.125*(i+1) for i in range(len(s.ids)));expressions=['.125*id']
    else:data=tuple((.125*(i+1),_position(s,i,True)[0]-.5*_position(s,i,True)[1],s.velocities[i][0]*s.masses[i]) for i in range(len(s.ids)));expressions=['.125*id','x-.5*y','vx*mass']
    names=tuple('field'+str(k) for k in range(columns));commands += ['variable '+name+' atom '+expression for name,expression in zip(names,expressions)];inputs=' '.join('v_'+name for name in names)
    if mode=='mean':commands += ['fix averaged selected ave/chunk 1 1 1 labels '+inputs+' norm all ave one'];access=lambda j,k:f'f_averaged[{j}][{k+1}]';broadcast=' '.join(f'f_averaged[{k+1}]' for k in range(1,columns+1))
    else:commands += ['compute reduced selected reduce/chunk labels '+mode+' '+inputs];access=lambda j,k:f'c_reduced[{j}]' if scalar else f'c_reduced[{j}][{k}]';broadcast='c_reduced' if scalar else ' '.join(f'c_reduced[{k}]' for k in range(1,columns+1))
    commands += ['compute broadcast receiving chunk/spread/atom labels '+broadcast];fields=[f'c_counts[{j}]' for j in chunks]+[access(j,k) for j in chunks for k in range(1,columns+1)];dump_fields=' c_broadcast' if scalar else ''.join(f' c_broadcast[{k}]' for k in range(1,columns+1));commands += ['dump observed all custom 1 spread.dump id'+dump_fields,'dump_modify observed sort id format float %.17g','thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','run 2'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-2500:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        row=line.split()
        if row and row[0]=='Step':reading=True
        elif row and row[0]=='Loop':reading=False
        elif reading and len(row)==len(fields)+1 and row[0] in ('0','1','2'):rows.append(tuple(map(float,row)))
    lines=(root/'spread.dump').read_text().splitlines();spread=[]
    for start,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):spread.append(np.array([list(map(float,row.split()))[1:] for row in lines[start+1:start+1+len(s.ids)]]))
    if len(rows)!=3 or len(spread)!=3:raise AssertionError('expected three reduction/spread frames')
    native=chunk_reduce(s,labels,data,mode=mode,chunks=chunks,ids=ids);distributed=spread_chunk_values(s,labels,native,ids=receive_ids);expected=np.array(tuple(native.counts)+tuple((1e20 if mode=='min' else -1e20 if mode=='max' else 0.) if value is None else value for row in native.rows for value in row));expected_spread=np.array(distributed).reshape(len(s.ids),columns);observed=np.array(rows)[:,1:];record=dict(case=label,frames=len(rows),empty_chunks=sum(n==0 for n in native.counts))
    if audit in ('min-cap','max-cap'):
        sentinel=1e20 if mode=='min' else -1e20
        if not np.all(observed[:,nchunk:]==sentinel) or native.rows[0][0]==sentinel:raise AssertionError('source fixed min/max initialization limit')
        record.update(reason='source fixed 1e20 min/max initialization clips finite data outside its initial bounds',source_value=sentinel,native_value=native.rows[0][0])
    elif audit in ('sum-overflow','mean-overflow'):
        if np.all(np.isfinite(observed[:,nchunk:])) or not np.all(np.isfinite(expected)):raise AssertionError('source sequential chunk sum range audit')
        record.update(reason='source sequential sum overflows before cancellation or mean normalization',native_value=native.rows[0][0])
    elif audit=='empty-min':
        if native.values!=(None,)*nchunk or not np.all(observed[:,nchunk:]==1e20) or not np.all(np.array(spread)==1e20) or np.any(expected_spread):raise AssertionError('empty minimum representation and spreading')
        record.update(reason='source empty minima and their spread use 1e20; native undefined values use None and explicit numeric defaults')
    else:
        error=float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected))));spread_error=float(np.max(abs(np.array(spread)-expected_spread)/np.maximum(1.,abs(expected_spread))))
        if not np.isfinite(error+spread_error) or max(error,spread_error)>3e-12:raise AssertionError((label,error,spread_error,rows,native,spread,distributed))
        record.update(max_scaled_error=error,max_scaled_spread_error=spread_error)
    clean=lambda values:json.dumps(values,indent=2,default=lambda value:float(value))+'\n';(root/'native.json').write_text(clean(dict(reduction=asdict(native),spread=distributed)));(root/'source.json').write_text(clean(dict(reduction=[[v if np.isfinite(v) else str(v) for v in row] for row in rows],spread=[[[v if np.isfinite(v) else str(v) for v in row] for row in frame] for frame in spread])));print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=binary_system();labels=(1,1,2,2);data=(.1,.3,-.2,.4)
    for ids in (None,s.ids[::2],()):
        for mode in ('sum','min','max','mean'):
            result=chunk_reduce(s,labels,data,mode=mode,ids=ids);chosen=set(s.ids if ids is None else ids);error=0.
            for label,row in zip(result.labels,result.rows):
                values=tuple(v for pid,assignment,v in zip(s.ids,labels,data) if pid in chosen and assignment==label);expected=fsum(values) if mode=='sum' else None if not values else min(values) if mode=='min' else max(values) if mode=='max' else fsum(values)/len(values)
                if expected is None:
                    if row!=(None,):raise AssertionError('undefined empty statistic')
                else:error=max(error,abs(row[0]-expected))
            if error>6e-17:raise AssertionError('closed chunk reduction')
            records.append(dict(case='closed-reduction',mode=mode,selected=ids,max_absolute_error=error))
    mean=chunk_reduce(s,labels,data,mode='mean');distributed=spread_chunk_values(s,labels,mean);error=abs(fsum(distributed)-fsum(data))
    if error>2*ulp(fsum(data)):raise AssertionError('mean spreading preserves sum within rounded-mean precision')
    records.append(dict(case='mean-spread-sum-identity',max_absolute_error=error));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[];labels=(1,1,2,2)
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step);data=tuple((position[0],velocity[1],mass) for position,velocity,mass in zip(current.positions,current.velocities,current.masses));result=[]
        for mode in ('sum','min','max','mean'):
            reduction=chunk_reduce(current,labels,data,mode=mode,chunks=(1,2,3),ids=s.ids[::2]);result.append(dict(reduction=asdict(reduction),spread=spread_chunk_values(current,labels,reduction)))
        return result
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(frame) for frame in frames]
            if [observe(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('chunk reductions and spreading after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[]
    for shape,group,labels,mode,kind in product(('point','sphere','body','mixed'),('all','half','empty'),((1,1,2,2),(0,1,2,0),(1,3,3,1)),('sum','min','max','mean'),('scalar','vector')):
        s=shaped(base,shape);records.append(compare(args,f'{shape}-{group}-{labels}-{mode}-{kind}',s,labels,mode=mode,kind=kind,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    for shape,mode,receivers in product(('point','sphere','body','mixed'),('sum','mean'),('all','opposite')):records.append(compare(args,f'receivers-{shape}-{mode}-{receivers}',shaped(base,shape),(0,1,2,0),mode=mode,ids=base.ids[::2],receivers=receivers))
    for mode in ('sum','min','max','mean'):records.append(compare(args,'boolean-'+mode,base,(1,1,2,2),mode=mode,kind='boolean'))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for mode,group in product(('sum','min','max','mean'),('all','half','empty')):records.append(compare(args,f'planar-{mode}-{group}',planar,(1,1,2,2),mode=mode,ids=None if group=='all' else base.ids[::2] if group=='half' else (),dimension=2))
    audits=[]
    for audit,mode in (('min-cap','min'),('max-cap','max'),('sum-overflow','sum'),('mean-overflow','mean')):audits.append(compare(args,'audit-'+audit,base,(1,1,1,1),mode=mode,kind='scalar',audit=audit))
    audits.append(compare(args,'audit-empty-min',base,(1,1,2,2),mode='min',kind='scalar',ids=(),receivers='all',audit='empty-min'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

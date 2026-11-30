"""Bond order, harmonic invariants and connected coordination against source."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import isfinite
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import (Cell,State,SpecialBonds,bond_orientational_order,orientational_coordination)
from benchmarks.structure import write_data
from tests.test_structure import cluster,crystal,brute_neighbors
from tests.test_orientation import q_oracle,w_oracle,zero_wigner


PROFILES=(('q',dict(degrees=(0,1,2,3,4,6,8),components=6)),
    ('all',dict(degrees=(0,2,4,6),wl=True,wl_hat=True,components=6)),
    ('hat',dict(degrees=(2,4,6),wl_hat=True,components=4)),
    ('w',dict(degrees=(4,6),wl=True)))


def compare(args,label,s,cutoff,neighbors,options,restricted=False,special=None,images=False,audit=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s,special);degrees=options.get('degrees',(4,6,8,10,12));component=options.get('components',6);order_ids=s.ids[::2] if restricted else None;centers=s.ids[1::2] if restricted else None;threshold=.7 if audit=='connection-offset' else .5
    def group(name,ids):return 'group '+name+(' id '+' '.join(str(s.ids.index(pid)+1) for pid in ids) if ids else ' empty')
    lines=['units lj','atom_style full','boundary '+' '.join('p' if p else 'f' for p in s.cell.periodic),'read_data system.data',f'pair_style zero {cutoff}','pair_coeff * *',f'neighbor {cutoff*.1:.17g} nsq','neigh_modify every 1 delay 0 check yes']
    if special:
        lines+=['special_bonds lj '+' '.join(map(str,special.lj))+' coul '+' '.join(map(str,special.coul))]
        if special.bonds:lines+=['bond_style harmonic','bond_coeff * 0 1']
    else:lines+=['special_bonds lj/coul 1 1 1']
    lines += [group('ordered',order_ids),group('centers',centers)] if restricted else ['group ordered union all','group centers union all']
    settings='cutoff '+str(cutoff)+' nnn '+('NULL' if neighbors is None else str(neighbors));command='compute qo ordered orientorder/atom '+settings+' degrees '+str(len(degrees))+' '+' '.join(map(str,degrees))
    if options.get('wl'):command+=' wl yes'
    if options.get('wl_hat'):command+=' wl/hat yes'
    if options.get('components') is not None:command+=' components '+str(options['components'])
    lines+=[command]
    if audit=='connection-offset':lines += [f'compute nc centers coord/atom orientorder qo {threshold}']
    else:lines += ['compute component ordered orientorder/atom '+settings+f' degrees 1 {component} components {component}',f'compute nc centers coord/atom orientorder component {threshold}']
    lines+=['dump output all custom 1 dump id c_qo[*] c_nc','dump_modify output sort id format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(lines)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    frames=[];lines=(root/'dump').read_text().splitlines()
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in lines[i+1:i+1+len(s.ids)]]))
    order=bond_orientational_order(s,cutoff,neighbors=neighbors,ids=order_ids,special_bonds=special,images=images,**options);connections=orientational_coordination(s,cutoff,degree=component,neighbors=neighbors,threshold=threshold,ids=centers,order_ids=order_ids,special_bonds=special,images=images);expected=np.array(order.source_rows);predicted=expected.copy();raw_order_error=0.;raw_connection_error=0.;predicted_connections=np.array(connections)
    if audit=='odd-w':
        # The source uses its even-degree permutation shortcut for odd l.
        # Reconstruct that reduced sum from the independently normalized
        # harmonic components for a single requested odd degree.
        l=degrees[0]
        from fractions import Fraction
        from math import factorial,sqrt
        def w3j(a,b,c):
            f=factorial;total=sum((Fraction((-1)**t,f(t)*f(t+a)*f(t-b)*f(l-t)*f(l-t-a)*f(l-t+b)) for t in range(max(0,-a,b),min(l,l-a,l+b)+1)),Fraction(0));square=Fraction(f(l)**3,f(3*l+1))*total*total
            for m in (a,b,c):square*=f(l+m)*f(l-m)
            return (-1)**c*(-1 if total<0 else 1)*sqrt(float(square)) if total else 0.
        for i,components in enumerate(order.components):
            norm=order.ql[i][0]*sqrt((2*l+1)/(4*np.pi));q=[z*norm for z in components];terms=[]
            for m1 in range(-l,1):
                for m2 in range((-m1)//2+1):
                    m3=-m1-m2;factor=1 if m1==0 else 6 if m2==0 or m2==m3 else 12;terms.append(factor*w3j(m1,m2,m3)*(q[m1+l]*q[m2+l]*q[m3+l]).real)
            wrong=sum(terms);predicted[i,1]=wrong/sqrt(2*l+1);predicted[i,2]=wrong/norm**3 if norm else 0.
    if audit=='length-threshold':predicted[:]=0.;predicted_connections[:]=0.
    if audit=='connection-offset':
        vectors=expected[:,len(degrees):len(degrees)+2*(2*component+1)];predicted_connections=np.zeros(len(s.ids))
        for i,star in enumerate(brute_neighbors(s,cutoff,images)):
            predicted_connections[i]=sum(float(np.dot(vectors[i],vectors[j]))>threshold for _,j,_ in star)
    errors=np.zeros(2)
    for frame in frames:
        raw_order_error=max(raw_order_error,float(np.max(abs(frame[:,1:-1]-expected))));raw_connection_error=max(raw_connection_error,float(np.max(abs(frame[:,-1]-connections))));errors=np.maximum(errors,[np.max(abs(frame[:,1:-1]-predicted)),np.max(abs(frame[:,-1]-predicted_connections))])
    if not np.all(np.isfinite(errors)) or errors[0]>3e-13 or errors[1]!=0.:raise AssertionError((label,errors))
    if audit=='length-threshold' and raw_order_error<.1:raise AssertionError('expected source absolute bond-length threshold')
    if audit=='odd-w' and raw_order_error<1e-4:raise AssertionError('expected nonzero source odd-degree invariant')
    if audit=='connection-offset' and raw_connection_error<1.:raise AssertionError('expected shifted source component columns')
    (root/'native.json').write_text(json.dumps(dict(standard_rows=order.rows,source_rows=order.source_rows,connections=connections),indent=2)+'\n');record=dict(case=label,frames=len(frames),atoms=len(s.ids),complete_images=images,max_order_error=float(errors[0]),connection_error=float(errors[1]))
    if audit:record.update(audit=audit,raw_order_error=raw_order_error,raw_connection_error=raw_connection_error)
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for tilted,neighbors in product((False,True),(None,3)):
        s=cluster();s=replace(s,cell=s.cell if tilted else Cell(s.cell.lengths));stars=brute_neighbors(s,2.8);p=bond_orientational_order(s,2.8,degrees=(0,1,2,3,4,6,8),neighbors=neighbors,wl=True,wl_hat=True)
        for i,(star,q,w) in enumerate(zip(stars,p.ql,p.wl)):
            star=sorted(star)[:neighbors] if neighbors is not None else star
            for l,actual,value in zip(p.degrees,q,w):
                error=abs(actual-q_oracle(star,l));w_error=abs(value-w_oracle(star,l)) if l<=6 else None
                if error>1e-15 or w_error is not None and w_error>3e-15:raise AssertionError(('independent orientational invariant',tilted,neighbors,i,l,error,w_error))
                records.append(dict(tilted=tilted,neighbors=neighbors,atom=i,degree=l,q_error=error,w_quadrature_error=w_error))
    s=cluster();a=bond_orientational_order(replace(s,cell=None),2.8,degrees=(2,4,6),neighbors=None,wl=True,wl_hat=True,components=6)
    for scale in (1e-200,1e-18,1e200):
        t=replace(s,cell=None,positions=tuple(tuple(v*scale for v in row) for row in s.positions));b=bond_orientational_order(t,2.8*scale,degrees=a.degrees,neighbors=None,wl=True,wl_hat=True,components=6);error=float(np.max(abs(np.array(a.rows)-np.array(b.rows))))
        if error>7e-15:raise AssertionError(('unit-scale covariance',scale,error))
        records.append(dict(scale=scale,max_invariant_component_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(cluster(),cell=Cell((8.,9.,10.)),velocities=((.01,.02,.03),)*5);p=NMPair(epsilon=.03);records=[]
    def observables(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));order=bond_orientational_order(current,2.4,degrees=(2,4,6),neighbors=None,wl=True,wl_hat=True,components=6)
        return dict(standard_rows=order.rows,source_rows=order.source_rows,connections=orientational_coordination(current,2.4,neighbors=None))
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*5)),('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));label='ensemble-'+geometry+'-'+bath;saved=args.out/(label+'.npz');continuation(saved,frames);expected=[observables(f) for f in frames];actual=[observables(f) for f in restart(saved,steps=4,pressure=True)]
            if actual!=expected[4:]:raise AssertionError('bond order after exact continuation')
            (args.out/(label+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=label,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for tilted,restricted,weights,neighbors in product((False,True),(False,True),('all','excluded','fractional'),(None,3)):
        s=cluster();s=replace(s,cell=s.cell if tilted else Cell(s.cell.lengths));special=SpecialBonds(tuple(zip(s.ids[:-1],s.ids[1:])),lj=(0.,)*3 if weights=='excluded' else (.2,.4,.6),coul=(0.,)*3) if weights!='all' else None
        for label,options in PROFILES:records.append(compare(args,f'cluster-{tilted}-{restricted}-{weights}-{neighbors}-{label}',s,2.8,neighbors,options,restricted,special))
    for kind,defect in product(('fcc','bcc'),(False,True)):
        s=crystal(kind,cells=2,defect=defect);cutoff=1.6 if kind=='fcc' else 1.9;n=12 if kind=='fcc' else 8
        for label,options in PROFILES:records.append(compare(args,f'crystal-{kind}-{defect}-{label}',s,cutoff,n,options))
    for tilt,basis in product((False,True),('single','mixed')):
        positions=((.2,.3,.4),(.9,.8,.7)) if basis=='mixed' else ((.2,.3,.4),);s=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((1.7,1.9,2.1),(.2,-.1,.3) if tilt else (0.,)*3),types=tuple(range(1,len(positions)+1)))
        for label,options in PROFILES:records.append(compare(args,f'primitive-{tilt}-{basis}-{label}',s,2.4,8 if basis=='mixed' else None,options,images=True))
    audits=[compare(args,'audit-odd-w',cluster(),2.8,None,dict(degrees=(3,),wl=True,wl_hat=True,components=3),audit='odd-w'),compare(args,'audit-connection-offset',crystal(cells=2),1.6,12,dict(degrees=(2,4,6),wl=True,wl_hat=True,components=6),audit='connection-offset')]
    scale=1e-18;s=cluster();tiny=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions),cell=Cell(tuple(v*scale for v in s.cell.lengths),tuple(v*scale for v in s.cell.tilts)));audits.append(compare(args,'audit-length-threshold',tiny,2.8*scale,None,PROFILES[1][1],audit='length-threshold'))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['frames'] for row in records))),flush=True)


if __name__=='__main__':main()

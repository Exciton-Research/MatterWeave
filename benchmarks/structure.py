"""Snapshot coordination, centrosymmetry and RDF against source and geometry."""

import argparse
from dataclasses import replace
from itertools import product,combinations
import json
from math import hypot,isfinite,pi
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import State,Cell,SpecialBonds,coordination_numbers,centrosymmetry,radial_distribution
from tests.test_structure import cluster,crystal,brute_neighbors,centro_oracle


PAIRS=((None,None),(1,2),(2,1),('1*2','2*3'),(3,3))


def write_data(path,s,special=None,dimension=3):
    bonds=special.bonds if special else ();index={pid:i+1 for i,pid in enumerate(s.ids)};rows=['Snapshot structure control','',f'{len(s.ids)} atoms','3 atom types']
    if bonds:rows += [f'{len(bonds)} bonds','1 bond types']
    for axis,length in zip('xyz',s.cell.lengths):rows += [f'{-.5*length if dimension==2 and axis=="z" else 0} {.5*length if dimension==2 and axis=="z" else length} {axis}lo {axis}hi']
    if any(s.cell.tilts):rows+=[' '.join(map(str,s.cell.tilts))+' xy xz yz']
    rows+=['','Masses','','1 1','2 1','3 1','','Atoms # full','']+[' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions))]
    if bonds:rows+=['','Bonds','']+[' '.join(map(str,(i+1,1,index[a],index[b]))) for i,(a,b) in enumerate(bonds)]
    path.write_text('\n'.join(rows)+'\n')


def compare(args,label,s,cutoff,n=4,dimension=3,restricted=False,special=None,images=False,axes=False,audit=None):
    pairs=PAIRS if dimension==3 or audit=='reverse-rdf' else (PAIRS[0],PAIRS[1],(2,None),PAIRS[3],PAIRS[4]);root=args.out/label;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s,special,dimension);center_ids=s.ids[::2] if restricted else None;neighbor_ids=s.ids[1::2] if restricted else None;rdf_ids=s.ids[:-1] if restricted else None
    def group(name,ids):return 'group '+name+(' id '+' '.join(str(s.ids.index(pid)+1) for pid in ids) if ids else ' empty')
    lines=['units lj',f'dimension {dimension}','atom_style full','boundary '+' '.join('p' if p or (dimension==2 and axis==2) else 'f' for axis,p in enumerate(s.cell.periodic)),'read_data system.data',f'pair_style zero {cutoff}','pair_coeff * *','neighbor .3 nsq','neigh_modify every 1 delay 0 check yes']
    if special:
        lines+=['special_bonds lj '+' '.join(map(str,special.lj))+' coul '+' '.join(map(str,special.coul))]
        if special.bonds:lines+=['bond_style harmonic','bond_coeff * 0 1']
    else:lines+=['special_bonds lj/coul 1 1 1']
    if restricted:lines += [group('centers',center_ids),group('targets',neighbor_ids),group('rdfgroup',rdf_ids)]
    else:lines += ['group centers union all','group targets union all','group rdfgroup union all']
    lines += [f'compute nc centers coord/atom cutoff {cutoff} group targets * 1 2 3',f'compute cs centers centro/atom {n} axes '+('yes' if axes else 'no'),f'compute rd rdfgroup rdf 13 * * 1 2 '+('2 1' if dimension==3 or audit=='reverse-rdf' else '2 *')+f' 1*2 2*3 3 3 cutoff {cutoff}','fix output all ave/time 1 1 1 c_rd[*] file rdf.dat mode vector format " %.17g"']
    fields=' '.join(f'c_nc[{i}]' for i in range(1,5))+(' '+' '.join(f'c_cs[{i}]' for i in range(1,11)) if axes else ' c_cs')
    lines += ['dump output all custom 1 dump id '+fields,'dump_modify output sort id format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(lines)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    frames=[];lines=(root/'dump').read_text().splitlines()
    for index,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in lines[index+1:index+1+len(s.ids)]]))
    counts=coordination_numbers(s,cutoff,type_sets=(None,1,2,3),ids=center_ids,neighbor_ids=neighbor_ids,images=images,special_bonds=special);cs=centrosymmetry(s,cutoff,n,axes=axes,ids=center_ids,images=images,special_bonds=special);rd=radial_distribution(s,cutoff,13,type_pairs=pairs,ids=rdf_ids,dimension=dimension,images=images,special_bonds=special)
    expected_cs=np.array(cs) if axes else np.array(cs)[:,None];errors=np.zeros(3);missing_axes=0;raw_axis_error=0.;undefined=set()
    if audit=='axes':
        for atom,star in enumerate(brute_neighbors(s,cutoff)):
            nearest=sorted(star)[:n];costs=sorted(sum((a+b)**2 for a,b in zip(first[2],second[2])) for first,second in combinations(nearest,2))
            if costs[1]>=cutoff*cutoff:undefined.update((atom*3+1,atom*3+2))
            if costs[0]>=cutoff*cutoff:undefined.add(atom*3)
    for frame in frames:
        cs_error=float(np.max(abs(frame[:,5]-expected_cs[:,0])))
        if axes:
            for slot,(first,second) in enumerate(zip(frame[:,6:].reshape(-1,3),expected_cs[:,1:].reshape(-1,3))):
                error=float(np.max(abs(np.outer(first,first)-np.outer(second,second))));raw_axis_error=max(raw_axis_error,error)
                if slot in undefined:missing_axes+=1
                else:cs_error=max(cs_error,error)
        errors=np.maximum(errors,[np.max(abs(frame[:,1:5]-counts)),cs_error,0.])
    source_rdf=np.array([list(map(float,line.split()[1:])) for line in (root/'rdf.dat').read_text().splitlines() if not line.startswith('#') and len(line.split())==12]).reshape(-1,13,11);predicted=np.array(rd.rows);raw_rdf_error=float(np.max(abs(source_rdf-predicted)))
    if audit=='reverse-rdf':predicted[:,6]*=rd.center_counts[2]/rd.neighbor_counts[2]
    errors[2]=np.max(abs(source_rdf-predicted))
    if not np.all(np.isfinite(errors)) or max(errors)>3e-12:raise AssertionError((label,errors))
    rdf_relative=float(np.max(abs(source_rdf-predicted)/np.maximum(1.,abs(predicted))))
    if errors[0]!=0 or errors[1]>3e-13 or rdf_relative>3e-14:raise AssertionError((label,errors,rdf_relative))
    if audit=='axes' and (not missing_axes or raw_axis_error<.1):raise AssertionError('expected source missing centrosymmetry axes')
    if audit=='reverse-rdf' and raw_rdf_error<.5:raise AssertionError('expected source reversed two-dimensional coordination error')
    (root/'native.json').write_text(json.dumps(dict(coordination=counts,centrosymmetry=cs,rdf=rd.rows,raw_counts=rd.counts),indent=2)+'\n');record=dict(case=label,frames=len(frames),atoms=len(s.ids),dimension=dimension,complete_images=images,axes=axes,max_errors=dict(coordination=float(errors[0]),centrosymmetry=float(errors[1]),rdf=float(errors[2]),rdf_scaled=rdf_relative))
    if audit:record.update(audit=audit,raw_rdf_error=raw_rdf_error,raw_axis_error=raw_axis_error,undefined_source_axis_slots=missing_axes)
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for dimension,tilted,images in product((2,3),(False,True),(False,True)):
        s=cluster()
        if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),cell=Cell((8.,9.,1.),(.3,0.,0.) if tilted else (0.,)*3,(True,True,False)))
        else:s=replace(s,cell=Cell((8.,9.,10.),s.cell.tilts if tilted else (0.,)*3))
        if images:s=replace(s,cell=Cell((2.7,2.9,3.1) if dimension==3 else (2.7,2.9,1.),s.cell.tilts,s.cell.periodic))
        cutoff=2.4;stars=brute_neighbors(s,cutoff,images);counts=coordination_numbers(s,cutoff,images=images)
        if counts!=tuple(map(len,stars)):raise AssertionError('independent directed lattice counts')
        actual=centrosymmetry(s,cutoff,4,images=images);expected=[centro_oracle(row,4) for row in stars];error=max(abs(a-b) for a,b in zip(actual,expected))
        if error>4e-14:raise AssertionError(('independent pair sums',error))
        rd=radial_distribution(s,cutoff,11,images=images,dimension=dimension);hist=[0]*11
        for star in stars:
            for r,j,delta in star:hist[min(int(r/cutoff*11),10)]+=1
        if tuple(row[0] for row in rd.counts)!=tuple(hist):raise AssertionError('independent RDF directed counts')
        volume=s.cell.volume if dimension==3 else s.cell.lengths[0]*s.cell.lengths[1];max_rdf_error=0.;running=0
        for index,count in enumerate(hist):
            low=index*cutoff/11;high=(index+1)*cutoff/11;shell=(4*pi/3*(high**3-low**3) if dimension==3 else pi*(high**2-low**2));ideal=len(s.ids)*(len(s.ids)-1);expected=count*volume/(shell*ideal);running+=count;max_rdf_error=max(max_rdf_error,abs(rd.values[index][0]-expected)/max(1.,abs(expected)))
            if abs(rd.coordination[index][0]-running/len(s.ids))>1e-14:raise AssertionError('independent cumulative coordination')
        if max_rdf_error>3e-15:raise AssertionError(('independent shell normalization',max_rdf_error))
        records.append(dict(dimension=dimension,tilted=tilted,images=images,coordination=counts,max_centrosymmetry_error=error,max_rdf_scaled_error=max_rdf_error))
    for kind in ('fcc','bcc'):
        s=crystal(kind);cutoff=1.6 if kind=='fcc' else 1.9;n=12 if kind=='fcc' else 8
        if coordination_numbers(s,cutoff)!=(n,)*len(s.ids) or centrosymmetry(s,cutoff,kind)!=(0.,)*len(s.ids):raise AssertionError('perfect crystal shells')
        defect=crystal(kind,defect=True);expected=2*n*(.073**2+.041**2+.029**2);actual=centrosymmetry(defect,cutoff,kind)[0]
        if abs(actual-expected)>3e-15:raise AssertionError('independent displaced-center symmetry')
        records.append(dict(crystal=kind,neighbors=n,defect_centrosymmetry=actual,analytic=expected))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(cluster(),cell=Cell((8.,9.,10.)),velocities=((.01,.02,.03),)*5);p=NMPair(epsilon=.03);records=[]
    def observables(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box))
        return dict(coordination=coordination_numbers(current,2.4),centrosymmetry=centrosymmetry(current,2.4,4,axes=True),rdf=radial_distribution(current,2.4,17,type_pairs=PAIRS).rows)
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*5)),('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));label='ensemble-'+geometry+'-'+bath;saved=args.out/(label+'.npz');continuation(saved,frames);expected=[observables(f) for f in frames];actual=[observables(f) for f in restart(saved,steps=4,pressure=True)]
            if actual!=expected[4:]:raise AssertionError('snapshot analysis after exact continuation')
            (args.out/(label+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=label,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for dimension,tilted,restricted,weights in product((2,3),(False,True),(False,True),('all','excluded','fractional','coulomb')):
        s=cluster();special=None
        if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),cell=Cell((8.,9.,1.),(.3,0.,0.) if tilted else (0.,)*3,(True,True,False)))
        elif not tilted:s=replace(s,cell=Cell(s.cell.lengths))
        if weights!='all':
            lj=(0.,0.,0.) if weights in ('excluded','coulomb') else (.2,.4,.6);coul=(.7,.8,.9) if weights=='coulomb' else (0.,0.,0.);special=SpecialBonds(tuple(zip(s.ids[:-1],s.ids[1:])),lj=lj,coul=coul)
        records.append(compare(args,f'cluster-{dimension}-{tilted}-{restricted}-{weights}',s,3.7 if dimension==3 else 2.8,dimension=dimension,restricted=restricted,special=special,axes=dimension==3 and weights!='excluded'))
    for kind,defect in product(('fcc','bcc'),(False,True)):
        records.append(compare(args,f'crystal-{kind}-{defect}',crystal(kind,defect=defect),1.6 if kind=='fcc' else 1.9,n=12 if kind=='fcc' else 8))
    for dimension,tilted,basis in product((2,3),(False,True),('single','mixed')):
        cell=Cell((1.7,1.9,2.1) if dimension==3 else (1.7,1.9,1.),(.2,-.1,.3) if tilted and dimension==3 else ((.2,0.,0.) if tilted else (0.,)*3),(True,True,dimension==3));positions=((.2,.3,.4),(.9,.8,.7)) if basis=='mixed' else ((.2,.3,.4),)
        if dimension==2:positions=tuple((x,y,0.) for x,y,z in positions)
        s=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),cell,types=tuple(range(1,len(positions)+1)));records.append(compare(args,f'primitive-{dimension}-{tilted}-{basis}',s,2.4,n=8 if basis=='mixed' else 4,dimension=dimension,images=True))
    planar=replace(cluster(),positions=tuple((x,y,0.) for x,y,z in cluster().positions),cell=Cell((8.,9.,1.),periodic=(True,True,False)))
    audits=[compare(args,'audit-reversed-2d-rdf',planar,2.8,dimension=2,restricted=True,audit='reverse-rdf'),compare(args,'audit-centro-axis-threshold',replace(cluster(),cell=Cell((8.,9.,10.))),2.8,axes=True,audit='axes')]
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['frames'] for row in records))),flush=True)


if __name__=='__main__':main()

"""Primitive MEAM, MS-MEAM and spline-MEAM screening versus source supercells."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np

from matterweave import (MEAM,MSMEAM,SplineMEAM,MEAMImages,State,Cell,evaluate,
    NoseHoover,IsotropicNPT,TriclinicNPT,Langevin)
from matterweave.array_md import periodic_md
from matterweave.cell_basis import canonical_cell
from benchmarks.rebo_images import compare,AMU
from benchmarks.particle_expressions import continuation
from tests.test_meam_images import fcc,alloy_state,wide_screen
from tests.test_meam_spline import model as angular_model,curve


def cases(root):
    library=root/'library.meam';ms=root/'library.msmeam';mixed=alloy_state()
    cu=MEAM.from_files(library,elements=('Cu',));ni=MEAM.from_files(library,elements=('Ni',))
    alloy=MEAM.from_files(library,elements=('Cu','Ni'))
    ga=MSMEAM.from_files(ms,elements=('Ga4',));hg=MSMEAM.from_files(ms,root/'HGa.msmeam',elements=('H','Ga4'))
    ti=SplineMEAM.from_file(root/'Ti.meam.spline',element='Ti');tio=SplineMEAM.from_file(root/'TiO.meam.spline')
    a=3.3;cell,_=canonical_cell(((-a/2,a/2,a/2),(a/2,-a/2,a/2),(a/2,a/2,-a/2)),(True,)*3)
    titanium=replace(fcc(a),cell=cell)
    wide,parent=wide_screen()
    rows=[('cu-fcc',fcc(3.62),cu,library),('ni-fcc',fcc(3.52),ni,library),('cu-ni',mixed,alloy,library),
        ('gallium',fcc(4.247),ga,ms),('hydrogen-gallium',mixed,hg,ms),('titanium',titanium,ti,root/'Ti.meam.spline'),
        ('titanium-oxygen',mixed,tio,root/'TiO.meam.spline'),('wide-screening',wide,parent,library)]
    mass={'Ti':47.867,'O':15.9994}
    result=[]
    for name,s,p,path in rows:
        table={label:mass[element] if type(p) is SplineMEAM else p.masses[p._labels[label]] for label,element in p.type_elements}
        result.append((name,replace(s,masses=tuple(table[t]*AMU for t in s.types)),p,path))
    return result


def compare_case(args,name,s,p,path,*,bath='static',copies=None):
    suffix='primitive' if copies is None else 'supercell-'+'x'.join(map(str,copies))
    folder=args.out/f'{name}-{suffix}-{bath}';folder.mkdir(parents=True,exist_ok=True)
    mapping=[dict(p.type_elements)[t] or 'NULL' for t in range(1,max(s.types)+1)]
    style='meam/spline' if type(p) is SplineMEAM else 'meam/ms' if type(p) is MSMEAM else 'meam'
    if type(p) is SplineMEAM:coefficient='model.rebo '+' '.join(mapping)
    else:
        lines=[]
        for key,indices,value in p.parameters:
            key+='('+','.join(map(str,indices))+')' if indices else ''
            lines.append(key+'='+ (repr(value) if isinstance(value,str) else format(value,'.17g')))
        (folder/'model.parameters').write_text('\n'.join(lines)+'\n')
        coefficient='model.rebo '+' '.join(p.elements)+' model.parameters '+' '.join(mapping)
    commands=([f'pair_style hybrid/overlay {style} zero {p.cutoff}',f'pair_coeff * * {style} '+coefficient,'pair_coeff * * zero']
        if 'NULL' in mapping else [f'pair_style {style}','pair_coeff * * '+coefficient])
    options=SimpleNamespace(lmp=args.lmp,out=args.out,potential=path.resolve())
    return compare(options,name,s,p,bath=bath,copies=copies,wrapper=MEAMImages,pair_commands=commands,neighbor_skin=2.)


def native_controls(args,rows):
    records=[];refinement={}
    for index in (2,4,6):
        name,s,parent,path=rows[index];p=MEAMImages(parent);count=len(s.ids)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*count,angular_velocities=((.1,.2,.3),)*count)),
                ('body',dict(semiaxes=((.2,.3,.4),)*count,angular_momenta=((.00001,.00002,.00003),)*count))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.005,.1))),
                    ('npt',dict(npt=TriclinicNPT(.005,.0001,.1,1.))),('langevin',dict(thermostat=Langevin(.005,.1,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                    dt=.000002,steps=8,pressure=True,**params,**control))
                case=f'{name}-ensemble-{geometry}-{bath}';continuation(args.out/(case+'.npz'),frames)
                records.append(dict(case=case,exact_restart=True))
        drifts=[];coarse=.00002 if index==4 else .00008;duration=.0005 if index==4 else .002
        for dt in (coarse,coarse/2,coarse/4):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=(p,),dt=dt,steps=round(duration/dt)))
            energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError((name,'NVE refinement',drifts,ratios))
        refinement[name]=dict(drifts=drifts,ratios=ratios)
    return records,refinement


def independent(rows):
    records=[]
    for index,expected in ((0,-3.54),(1,-4.45),(3,-2.897)):
        name,s,parent,path=rows[index];a=evaluate(s,(MEAMImages(parent),),virial=True);error=abs(a.energy-expected)
        if a.forces!=((0.,)*3,) or error>1e-9:raise AssertionError((name,'cohesive energy',a.energy,error))
        records.append(dict(kind='cohesive',case=name,expected=expected,max_error=error))
    quadratic=curve(lambda n:n*n,lambda n:2*n,(-20.,-10.,0.,10.,20.))
    parent=replace(angular_model(),embedding=(quadratic,));s=replace(fcc(3.),cell=Cell((1.6,)*3))
    a=evaluate(s,(MEAMImages(parent),),virial=True);error=abs(a.energy-169.)
    if a.forces!=((0.,)*3,) or error>2e-12:raise AssertionError(('26-image angular energy',a))
    records.append(dict(kind='angular_image_identity',neighbors=26,cosine_sum=-13.,expected_energy=169.,max_error=error))
    name,s,parent,path=rows[-1];p=MEAMImages(parent);lo,hi=-.0002,.0002
    def shifted(value):return replace(s,positions=(*s.positions[:2],(s.positions[2][0],s.positions[2][1]+value,s.positions[2][2])))
    nodes,weights=np.polynomial.legendre.leggauss(16);work=0.
    for node,weight in zip(nodes,weights):
        offset=(lo+hi)/2+(hi-lo)*float(node)/2
        work-=float(weight)*evaluate(shifted(offset),(p,)).forces[2][1]*(hi-lo)/2
    difference=evaluate(shifted(hi),(p,)).energy-evaluate(shifted(lo),(p,)).energy;error=abs(difference-work)
    if error>2e-11:raise AssertionError(('translated screener force-work',difference,work,error))
    records.append(dict(kind='translated_screener_force_work',energy_difference=difference,integrated_force=work,max_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=cases(args.potentials.resolve());controls=[]
    for name,s,p,path in rows:
        for bath in ('static','nve','nvt'):controls.append(compare_case(args,name,s,p,path,bath=bath))
        if all(s.cell.periodic):controls.append(compare_case(args,name,s,p,path,bath='npt'))
        counts=tuple(4 if flag else 1 for flag in s.cell.periodic)
        controls.append(compare_case(args,name,s,p,path,copies=counts))
    name,s,parent,path=rows[2]
    for label,records in (('ialloy1',(('ialloy',(),1),)),('ialloy2',(('ialloy',(),2),)),
            ('dynamic-background',(('bkgd_dyn',(),1),)),('mixture-reference',(('mixture_ref_t',(),1),)),
            ('second-neighbor',(('nn2',(1,1),1),('nn2',(1,2),1),('nn2',(2,2),1)))):
        controls.append(compare_case(args,name+'-'+label,s,replace(parent,parameters=records),path))
    diagnostics=[]
    for index in (2,4,6):
        name,s,p,path=rows[index];p=replace(p,type_elements=(*p.type_elements,(3,None)))
        s=replace(s,ids=(0,1,2),types=(1,2,3),masses=(*s.masses,5.*AMU),charges=(0.,)*3,
            positions=(*s.positions,s.positions[0]),velocities=(*s.velocities,(.02,.01,-.01)))
        if type(p) is SplineMEAM:
            try:compare_case(args,name+'-null',s,p,path)
            except RuntimeError as exc:
                if 'requires one atom type per element' not in str(exc):raise
                folder=args.out/(name+'-null-primitive-static');(folder/'source-rejection.txt').write_text(str(exc)+'\n')
                active=evaluate(rows[index][1],(MEAMImages(rows[index][2]),));actual=evaluate(s,(MEAMImages(p),))
                if actual.energy!=active.energy or actual.forces[-1]!=(0.,)*3:raise AssertionError('spline NULL image extension')
                diagnostics.append(dict(case=name+'-null',source_rejects_extra_type=True,native_energy=actual.energy,
                    native_matches_active_cell=True))
            else:raise AssertionError('source spline NULL type restriction changed')
        else:controls.append(compare_case(args,name+'-null',s,p,path))
    native,refinement=native_controls(args,rows)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=controls,
        potential_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in {row[3] for row in rows}},
        native_ensembles=native,refinement=refinement,independent=independent(rows),source_diagnostics=diagnostics,
        exact_continuations=sum(row['exact_restart'] for row in controls)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(controls),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

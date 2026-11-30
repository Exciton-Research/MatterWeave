"""Mixed funcfl grids and signed cross products against source trajectories."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import EAM,PeriodicImages,State,Cell,NoseHoover,IsotropicNPT,Langevin,evaluate
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from benchmarks.tersoff_zbl import MVV2E,BOLTZ,PRESSURE
from tests.test_funcfl_alloy import write_files,dimer,dimer_reference


def system(elements,cell):
    mapping=tuple(enumerate(elements+(elements[0],None),1));count=len(mapping)
    positions=((.4,.5,.6),(2.4,1.4,1.2),(3.6,3.,2.4),(1.,3.2,3.5))[:count-1]
    positions+=(positions[1],)
    velocities=((.01,-.02,.03),(-.02,.01,.01),(.03,-.01,.02),(.01,.01,-.01))[:count-1]+((0.,)*3,)
    return State(range(count),(1.,2.,3.,1.5,5.)[:count],positions,velocities,cell,types=tuple(range(1,count+1))),mapping


def compare(args,name,files,s,mapping,bath='nve',images=True):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);local=[]
    for element,path in files:
        dest=root/(element+'.eam');shutil.copyfile(path,dest);local.append((element,dest))
    parent=EAM.from_funcfl_alloy(local,type_elements=mapping);p=PeriodicImages(parent) if images else parent
    paths={element:path.name for element,path in local}
    excluded=any(e is None for _,e in mapping)
    lines=['pair_style hybrid eam zero '+str(parent.cutoff)] if excluded else ['pair_style eam']
    for t,element in mapping:
        if element is not None:lines.append(f'pair_coeff {t} {t} '+('eam ' if excluded else '')+paths[element])
    if excluded:
        null={t for t,e in mapping if e is None}
        lines += [f'pair_coeff {i} {j} zero' for i in range(1,max(s.types)+1) for j in range(i,max(s.types)+1)
                  if i in null or j in null]
    lines += [f'mass {t} {s.masses[s.types.index(t)]/MVV2E:.17g}' for t in sorted(set(s.types))]
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate',f'fix bath all nvt temp {.1/BOLTZ:.17g} {.1/BOLTZ:.17g} .3 tchain 3',
            'fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate',f'fix bath all npt temp {.1/BOLTZ:.17g} {.1/BOLTZ:.17g} .3 iso '+
            f'{.001*PRESSURE:.17g} {.001*PRESSURE:.17g} 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt=.0001;steps=8
    source=replace(s,masses=tuple(m/MVV2E for m in s.masses))
    rows,atoms,cells=reference(root,args.lmp,source,{},lines,dt,steps,fixes=fixes,units='metal',
        record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=[p],dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]/PRESSURE)),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-8:raise AssertionError(('source funcfl alloy',name,errors))
    continuation(root/'restart.npz',frames)
    row=dict(case=name,bath=bath,images=images,particles=len(s.ids),frames=len(frames),exact_restart=True,
        dr=parent.dr,drho=parent.drho,nr=len(parent.density[0]),nrho=len(parent.embedding[0]),
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_kinetic','max_pressure','max_cell'),map(float,errors))))
    print(json.dumps(row),flush=True);return row


def independent(files):
    p=EAM.from_funcfl_alloy(files);records=[]
    for r in (.73,1.37,2.11,2.51):
        actual=evaluate(dimer(r),[p],virial=True);energy,slope=dimer_reference(r)
        error=max(abs(actual.energy-energy),abs(actual.forces[1][0]+slope),abs(actual.virial[0]+r*slope))
        if error>1.3e-13:raise AssertionError('analytic mixed funcfl dimer')
        records.append(dict(distance=r,energy=actual.energy,reference_energy=energy,force_x=actual.forces[1][0],
            reference_force_x=-slope,virial_xx=actual.virial[0],reference_virial_xx=-r*slope,max_error=error))
    drifts=[];s=dimer()
    for dt in (.004,.002,.001):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
            potentials=[p],dt=dt,steps=round(.08/dt)))
        energies=[f.potential_energy+f.kinetic_energy for f in frames]
        drifts.append(max(abs(e-energies[0]) for e in energies))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if any(not 3.5<v<4.5 for v in ratios):raise AssertionError(('funcfl energy refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,refinement_ratios=ratios)


def ensembles(args,files):
    elements=tuple(e for e,_ in files);s,mapping=system(elements,Cell((4.8,4.5,5.)))
    p=PeriodicImages(EAM.from_funcfl_alloy(files,type_elements=mapping));n=len(s.ids);records=[]
    for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*n)),
            ('body',dict(semiaxes=((.2,.3,.4),)*n,angular_momenta=((.01,.02,.03),)*n))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[p],dt=.0001,steps=8,pressure=True,**geometry,**control))
            continuation(args.out/f'ensemble-{kind}-{bath}.npz',frames)
            records.append(dict(kind=kind,bath=bath,exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);comparisons=[]
    synthetic=write_files(args.out/'synthetic',3);analytic,refine=independent(synthetic[:2])
    provenance={}
    material=(('Cu',args.potentials/'Cu_u3.eam'),('Ni',args.potentials/'Ni_u3.eam'),('Ag',args.potentials/'Ag_u3.eam'))
    for _,path in material:provenance[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    cells=(('triclinic',Cell((4.8,4.5,5.),(.4,-.2,.3))),
        ('slab',Cell((4.8,4.5,5.),(.4,0.,0.),(True,True,False))),
        ('wire',Cell((4.8,4.5,5.),periodic=(True,False,False))))
    for label,files in (('synthetic-binary',synthetic[:2]),('synthetic-ternary',synthetic),
            ('cu-ni',material[:2]),('cu-ni-ag',material),('ni-ag',material[1:])):
        for geometry,cell in cells:
            s,mapping=system(tuple(e for e,_ in files),cell)
            comparisons.append(compare(args,label+'-'+geometry,files,s,mapping))
        s,mapping=system(tuple(e for e,_ in files),Cell((4.8,4.5,5.)))
        for bath in ('nvt','npt'):comparisons.append(compare(args,label+'-'+bath,files,s,mapping,bath))
    comparisons.append(compare(args,'analytic-dimer',synthetic[:2],replace(dimer(),ids=(0,1)),((1,'X'),(2,'Y')),images=False))
    # Explicitly shorten X to exercise source clamping beyond its own grid.
    short=args.out/'short';short_files=write_files(short,2);path=short_files[0][1]
    lines=path.read_text().splitlines();grid=lines[2].split();grid[2]='11';grid[4]='1';lines[2]=' '.join(grid)
    lines[4]=' '.join(lines[4].split()[:11]);lines[5]=' '.join(lines[5].split()[:11]);path.write_text('\n'.join(lines)+'\n')
    s,mapping=system(('X','Y'),cells[0][1]);comparisons.append(compare(args,'short-grid-clamp',short_files,s,mapping))
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,
        analytic_dimers=analytic,energy_refinement=refine,ensemble_continuations=ensembles(args,synthetic),
        potential_sha256=provenance,reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MANYBODY',
        conventions='All supplied funcfl files are active. Common grid spacings are componentwise maxima; '
        'positive extent/spacing counts use source lround and omit the extra endpoint. Four-point Lagrange '
        'resampling retains source end clamps before the usual native five-point Hermite interpolation. '
        'Cross r*phi tables use signed resampled Z_i*Z_j with the literal 27.2*0.529 conversion. '
        'The cutoff is the largest file cutoff. Native interpolation/extrapolation conventions are '
        'unchanged; matched controls avoid its existing last-grid extrapolation difference. '
        'Aliases and NULL retain complete primitive-cell density sums. Explicit masses are reset '
        'after source pair_coeff. NULL uses hybrid zero only for excluded pairs, preserving active '
        'EAM off-diagonal mixing without an overlay on active diagonals. Metal '
        'mass/temperature/pressure units and full 3N temperature are '
        'matched, with MTK-off pressure at a fixed origin. Published files are unchanged and hashed.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

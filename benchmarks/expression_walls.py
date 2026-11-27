"""Native expression/outside walls against unmodified reference and work laws."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import ExpressionWall,OutsideHarmonicWall,State,Cell,NoseHoover,AxisNPT
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference


def compare(name,wall,lmp,out,steps=0,bath='nve'):
    outside = isinstance(wall,OutsideHarmonicWall)
    axis,sign = 'xyz'.index(wall.face[0]),1. if wall.face.endswith('lo') else -1.
    x = np.random.default_rng(419).uniform(2.,5.,(5,3))
    distances = (.3,0.,-.3,-1.,-2.6) if outside else (.3,.6,.95,1.8,2.6)
    if steps and not outside:
        distances = (.8,1.1,1.7,2.499,2.6)
    for row,distance in zip(x,distances):
        row[axis] = wall.position+sign*distance
    v = np.random.default_rng(821).normal(0.,.1,(5,3)) if steps else np.zeros((5,3))
    periodic = [True]*3
    periodic[axis] = wall.allow_periodic
    state = State(range(5),[1.]*5,x,v,Cell((8.,)*3,periodic=periodic))
    options = dict(nvt=NoseHoover(.2,.2)) if bath == 'nvt' else (
        dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False)) if bath == 'npt' else {})
    frames = list(periodic_md(x,v,state.cell,potentials=[wall],dt=.0001,steps=steps,pressure=True,**options))
    commands = ['pair_style zero 2.5','pair_coeff * *']
    group = 'all'
    if wall.particles is not None:
        group = 'selected'
        commands += ['group selected id '+' '.join(str(i+1) for i in wall.particles)]
    params = (f'{wall.epsilon} 0 {wall.cutoff}' if outside else f'"{wall.expression}" {wall.cutoff}')
    style = 'harmonic/outside' if outside else 'lepton'
    commands += [f'fix walls {group} wall/{style} {wall.face} {wall.position} {params} units box pbc '+('yes' if wall.allow_periodic else 'no'),
                 'fix_modify walls energy yes virial yes']
    fixes = []
    if bath == 'nvt':
        fixes = ['unfix integrate','fix integrate all nvt temp .2 .2 .2 tchain 1','fix_modify integrate temp full']
    elif bath == 'npt':
        fixes = ['unfix integrate','fix integrate all npt temp .2 .2 .2 x .001 .001 1 y .001 .001 1 couple xy mtk no tchain 1 pchain 1 fixedpoint 0 0 0',
                 'fix_modify integrate temp full press tensor']
    with TemporaryDirectory() as tmp:
        thermo,atoms,boxes = reference(Path(tmp),lmp,state,{},commands,.0001,steps,fixes=fixes,record_boxes=True,independent_thermo=True)
    maximum = np.zeros(7)
    raw_pressure = 0.
    for f,row,snapshot,box in zip(frames,thermo,atoms,boxes):
        pressure = np.array(row[5:11],copy=True)
        raw_pressure = max(raw_pressure,float(np.max(abs(np.array(f.pressure_tensor)-pressure))))
        if not outside:
            # The source's LEPTON wall v_tally uses -r*F; analytic walls use
            # +r*F. Preserve the raw result and apply this known correction.
            distance = sign*(snapshot[:,axis+1]-wall.position)
            traction = np.sum(distance*sign*snapshot[:,axis+7])
            pressure[axis] += 2.*traction/np.prod(box)
        maximum = np.maximum(maximum,[np.max(abs(f.positions-snapshot[:,1:4])),np.max(abs(f.velocities-snapshot[:,4:7])),
            np.max(abs(f.forces-snapshot[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.array(f.pressure_tensor)-pressure)),np.max(abs(f.settings.box-box))])
    if max(maximum) > 1e-9:
        raise AssertionError((name,maximum))
    exact = None
    if steps:
        middle = steps//2
        checkpoint = out/(name+'.npz')
        save_checkpoint(checkpoint,frames[middle])
        for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
            for key in ('positions','velocities','forces','npt_rates'):
                if getattr(a,key) is not None:
                    np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            if a.potential_energy != b.potential_energy or a.extended_energy != b.extended_energy:
                raise AssertionError('inexact formula continuation')
        exact = True
    result = dict(case=name,wall='outside_harmonic' if outside else 'expression',
        expression=None if outside else wall.expression,face=wall.face,frames=len(frames),exact_restart=exact,
        raw_pressure_difference=raw_pressure,
        **{key:float(value) for key,value in zip(('max_position','max_velocity','max_force','max_energy',
                    'max_kinetic_energy','max_pressure_corrected','max_cell'),maximum)})
    print(json.dumps(result),flush=True)
    return result


def work_checks():
    errors = []
    for dt in (.004,.002,.001):
        frames = list(periodic_md([(2.,2.,.6),(3.,3.,1.1)],[(.1,.2,.3),(-.2,.1,-.1)],
            Cell((8.,8.,4.),periodic=(True,True,False)),
            potentials=[OutsideHarmonicWall(position=1.,epsilon=.4)],dt=dt,steps=round(.1/dt)))
        energy = [f.potential_energy+f.kinetic_energy for f in frames]
        errors.append(max(abs(e-energy[0]) for e in energy))
    ratios = [errors[i]/errors[i+1] for i in range(2)]
    if min(ratios) < 3.8:
        raise AssertionError('outside wall work convergence')
    return dict(timesteps=[.004,.002,.001],unbounded_outside_energy_error=errors,refinement_ratios=ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    formulas = (
        '.3*(r-rc)^2',
        '4*eps*((sig/r)^12-(sig/r)^6);eps=.3;sig=.5',
        'depth*(a*a-2*a);a=exp(-1.3*(r-.9));depth=.3',
        'a^2+a*b+b^2;a=r+.1;b=sin(r)',
        'r^r/(1+r)+log(1+r)')
    for i,formula in enumerate(formulas):
        for face in ('xlo','xhi','ylo','yhi','zlo','zhi'):
            wall = ExpressionWall(formula,face=face,position=.25 if face.endswith('lo') else 7.75)
            results.append(compare(f'formula-{i}-{face}',wall,args.lmp,args.out))
        wall = ExpressionWall(formula,position=.25)
        for selection in (dict(particles=(0,2,4)),dict(allow_periodic=True)):
            tag = 'selected' if 'particles' in selection else 'periodic'
            results.append(compare(f'formula-{i}-{tag}',replace(wall,**selection),args.lmp,args.out))
        for bath in ('nve','nvt','npt'):
            results.append(compare(f'formula-{i}-{bath}',wall,args.lmp,args.out,6,bath))
    # Shift function arguments into their real domains for every sample/rc.
    for name in ('sqrt','exp','log','sin','cos','sec','csc','tan','cot','asin','acos','atan',
                 'sinh','cosh','tanh','erf','erfc','abs','step','delta','floor','ceil'):
        formula = name+'(.1*r+.2)'
        if name in ('step','delta','floor','ceil'):
            formula += '+.01*r^2'
        results.append(compare('function-'+name,ExpressionWall(formula,position=.25),args.lmp,args.out))
    for formula,tag in (('min(r,1.1)','min'),('max(r,1.1)','max'),('select(step(r-1),r^2,2*r)','select')):
        results.append(compare('function-'+tag,ExpressionWall(formula,position=.25),args.lmp,args.out))
    for face in ('xlo','xhi','ylo','yhi','zlo','zhi'):
        wall = OutsideHarmonicWall(face=face,position=3. if face.endswith('lo') else 5.,epsilon=.4,cutoff=2.)
        results.append(compare('outside-'+face,wall,args.lmp,args.out))
    wall = OutsideHarmonicWall(position=3.,epsilon=.4,cutoff=2.)
    for selection in (dict(particles=(0,2,4)),dict(allow_periodic=True)):
        tag = 'selected' if 'particles' in selection else 'periodic'
        results.append(compare('outside-'+tag,replace(wall,**selection),args.lmp,args.out))
    for bath in ('nve','nvt','npt'):
        results.append(compare('outside-'+bath,wall,args.lmp,args.out,6,bath))
    failures = []
    for formula in ('step(.1*r+.2)','delta(.1*r+.2)','floor(.1*r+.2)','ceil(.1*r+.2)','r'):
        try:
            compare('reference-degenerate-'+str(len(failures)),ExpressionWall(formula,position=.25),args.lmp,args.out)
        except RuntimeError as exc:
            if "getVariableReference: Unknown variable 'r'" not in str(exc):
                raise
            failures.append(dict(expression=formula,native_energy_force=ExpressionWall(formula).energy_force(.6),
                source_error="getVariableReference: Unknown variable 'r'",
                reason='The source unconditionally looks up r in its compiled derivative even when that derivative is constant.'))
        else:
            raise AssertionError('expected reference constant-derivative failure')
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=results,work=work_checks(),
        reference_constant_derivative_failures=failures,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial LEPTON',
        conventions='Unmodified source. Native expression walls retain +distance*particle_force wall traction, like analytic wall styles; LEPTON instead tallies its negative. Both raw pressure discrepancy and correction using source distances/forces are recorded. Force/energy comparisons need no correction. Only transverse xy pressure is controlled for z-wall trajectories, with MTK off. Outside cutoff bands retain source energy truncation and unsigned penetration traction; the native default without a cutoff is checked independently for conservative outside work.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

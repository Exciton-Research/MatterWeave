"""Multiple periodic images: small-cell pair trajectories and cell work."""

import argparse
from dataclasses import replace
import json
from math import erfc,exp,pi,sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (PeriodicImages,LennardJones,LennardJonesMixture,TabulatedPair,Morse,
    Buckingham,Yukawa,SoftPair,Coulomb,Class2LennardJones,State,Cell,NoseHoover,AxisNPT,evaluate)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.neighbors import image_pairs
from benchmarks.native_physics import reference,configuration


def models():
    pairs = [('lj-energy',LennardJones(.1,.2,2.1,skin=.2)),
        ('lj-force',LennardJones(.1,.2,2.1,cutoff_mode='force_shift')),
        ('lj-quadratic',LennardJones(.1,.2,2.1,cutoff_mode='quadratic_shift')),
        ('class2',Class2LennardJones(((1,1,.1,.2,2.1),(2,2,.2,.3,1.9)),cutoff_mode='energy_shift',skin=.2)),
        ('soft',SoftPair(amplitude=.1,cutoff=2.1))]
    for mix in ('geometric','arithmetic','sixthpower'):
        pairs.append(('mixture-'+mix,LennardJonesMixture(((1,1,.1,.2,2.1),(2,2,.2,.3,1.9)),mix=mix,skin=.2)))
    for mode in ('energy_shift','force_shift'):
        pairs += [('morse-'+mode,Morse(depth=.1,alpha=2.,length=.5,cutoff=2.1,cutoff_mode=mode)),
            ('buckingham-'+mode,Buckingham(amplitude=.2,rho=.3,dispersion=.001,cutoff=2.1,cutoff_mode=mode)),
            ('yukawa-'+mode,Yukawa(amplitude=.2,kappa=.8,cutoff=2.1,cutoff_mode=mode))]
    for method in ('cut','debye','dsf'):
        pairs.append(('coulomb-'+method,Coulomb(cutoff=2.1,method=method,alpha=.3,kappa=.8)))
    radii = tuple(sqrt(.05**2+i*(2.4**2-.05**2)/31) for i in range(32))
    pairs += [('table-linear',TabulatedPair(radii,tuple(r*r for r in radii),tuple(-2*r for r in radii))),
        ('table-hermite',TabulatedPair((.05,.8,1.6,2.4),tuple((r-.7)**2 for r in (.05,.8,1.6,2.4)),
                    tuple(-2*(r-.7) for r in (.05,.8,1.6,2.4)),interpolation='hermite',skin=.2))]
    return pairs


def source(pair,labels):
    if type(pair) in (LennardJones,LennardJonesMixture):
        if pair.cutoff_mode == 'quadratic_shift':
            eps,sigma,rc = pair.epsilon,pair.sigma,pair.cutoff
            c6 = (sigma/rc)**6
            energy = 4.*eps*c6*(c6-1.)
            force = 24.*eps*c6*(2.*c6-1.)/rc
            expression = f'4*{eps:.17g}*(({sigma:.17g}/r)^12-({sigma:.17g}/r)^6)-({energy:.17g})+(r^2-{rc:.17g}^2)*({force:.17g})/(2*{rc:.17g})'
            return [f'pair_style lepton {rc:.17g}',f'pair_coeff * * "{expression}"']
        style = 'lj/smooth/linear' if pair.cutoff_mode == 'force_shift' else 'lj/cut'
        commands = [f'pair_style {style} {pair.cutoff:.17g}']
        if type(pair) is LennardJones:
            commands += [f'pair_coeff * * {pair.epsilon:.17g} {pair.sigma:.17g}']
        else:
            commands += [f'pair_coeff {a} {b} {e:.17g} {s:.17g} {rc:.17g}'
                         for a,b,e,s,rc in pair.coefficients if a in labels and b in labels]
            commands += ['pair_modify mix '+pair.mix]
        if style == 'lj/cut':
            commands += ['pair_modify shift yes tail no']
        return commands
    if type(pair) is Class2LennardJones:
        return [f'pair_style lj/class2 {pair.cutoff:.17g}',f'pair_modify shift yes tail no mix {pair.mix}']+[
            f'pair_coeff {a} {b} {e:.17g} {s:.17g} {rc:.17g}'
            for a,b,e,s,rc in pair.coefficients if a in labels and b in labels]
    if type(pair) is TabulatedPair:
        expression = 'r^2' if pair.interpolation == 'linear' else '(r-.7)^2'
        return [f'pair_style lepton {pair.cutoff:.17g}',f'pair_coeff * * "{expression}"']
    if type(pair) in (Morse,Buckingham,Yukawa) and pair.cutoff_mode == 'force_shift':
        rc = pair.cutoff
        if type(pair) is Morse:
            d,a,r0 = pair.depth,pair.alpha,pair.length
            expression = f'{d:.17g}*(exp(-2*{a:.17g}*(r-{r0:.17g}))-2*exp(-{a:.17g}*(r-{r0:.17g})))'
            at_cut = exp(-a*(rc-r0))
            energy,force = d*(at_cut*at_cut-2.*at_cut),2.*d*a*(at_cut*at_cut-at_cut)
        elif type(pair) is Buckingham:
            A,rho,C = pair.amplitude,pair.rho,pair.dispersion
            expression = f'{A:.17g}*exp(-r/{rho:.17g})-{C:.17g}/r^6'
            energy,force = A*exp(-rc/rho)-C/rc**6,A*exp(-rc/rho)/rho-6.*C/rc**7
        else:
            A,k = pair.amplitude,pair.kappa
            expression = f'{A:.17g}*exp(-{k:.17g}*r)/r'
            energy,force = A*exp(-k*rc)/rc,A*exp(-k*rc)*(k+1./rc)/rc
        expression += f'-({energy:.17g})+(r-{rc:.17g})*({force:.17g})'
        return [f'pair_style lepton {rc:.17g}',f'pair_coeff * * "{expression}"']
    topology,commands = configuration(pair)
    if topology:
        raise ValueError('image benchmark requires central nonbonded pairs')
    if hasattr(pair,'cutoff_mode') and pair.cutoff_mode == 'energy_shift':
        commands += ['pair_modify shift yes']
    return commands


def system(kind):
    shapes = dict(orthogonal=Cell((1.3,1.5,1.7)),tilted=Cell((1.3,1.5,1.7),(.35,.1,.2)),
        slab=Cell((1.3,1.5,1.7),periodic=(True,True,False)),
        wire=Cell((1.3,1.5,1.7),periodic=(True,False,False)),
        tilted_slab=Cell((1.3,1.5,1.7),(.35,0.,0.),periodic=(True,True,False)),
        self=Cell((.8,1.1,1.2),(.2,.1,.15)))
    cell = shapes[kind]
    fractional = ((.1,.2,.3),) if kind == 'self' else ((.1,.2,.3),(.6,.55,.45),(.7,.1,.8))
    x = [cell.cartesian(f) for f in fractional]
    n = len(x)
    return State(range(n),[1.] if n == 1 else [1.,2.,1.],x,
        [( .01,.02,.03)] if n == 1 else [(.01,.02,.03),(-.02,.01,0.),(.01,-.02,-.03)],cell,
        types=[1] if n == 1 else [1,2,1],charges=[1.] if n == 1 else [.4,-.3,-.1])


def dsf_correction(state,pair):
    """Exact erfc minus the source's interior polynomial; cutoff is exact."""
    energy,forces,virial = 0.,np.zeros((len(state.ids),3)),np.zeros(6)
    for i,j,delta,squared in image_pairs(state,pair.cutoff):
        r = sqrt(squared)
        x = pair.alpha*r
        t = 1./(1.+.3275911*x)
        polynomial = t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-x*x)
        difference = state.charges[i]*state.charges[j]*(erfc(x)-polynomial)/pair.dielectric
        energy += difference/r
        force = np.asarray(delta)*(difference/(r*squared))
        if i != j:
            forces[i] += force
            forces[j] -= force
        virial += np.array([delta[a]*force[b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
    return energy,forces,virial


def compare(name,state,pair,args,bath='nve'):
    p = PeriodicImages(pair)
    fixes,options = [],{}
    if bath == 'nvt':
        options = dict(nvt=NoseHoover(.02,.2))
        fixes = ['unfix integrate','fix integrate all nvt temp .02 .02 .2 tchain 1','fix_modify integrate temp full']
    elif bath == 'npt':
        control = AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False)
        options = dict(npt=control)
        fixes = ['unfix integrate',f'fix integrate all npt temp .02 .02 .2 x .001 .001 1 y .001 .001 1 couple xy tchain {control.tchain} pchain {control.pchain} mtk no fixedpoint 0 0 0',
                 'fix_modify integrate temp full press tensor']
    dt,steps = .0001,6
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = reference(Path(tmp),args.lmp,state,{},source(pair,set(state.types)),dt,steps,
            fixes=fixes,record_cells=True,independent_thermo=True)
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
        types=state.types,charges=state.charges,potentials=[p],dt=dt,steps=steps,pressure=True,**options))
    maximum,corrected = np.zeros(8),np.zeros(3)
    dsf = type(pair) is Coulomb and pair.method == 'dsf'
    for f,t,a,cell in zip(frames,thermo,atoms,cells):
        maximum = np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(f.settings.box)-cell.lengths)),
            np.max(abs(np.asarray(f.settings.cell.tilts if f.settings.cell is not None else (0.,)*3)-cell.tilts))])
        if dsf:
            current = replace(state,positions=a[:,1:4],velocities=a[:,4:7],cell=cell)
            result = evaluate(current,[p],virial=True)
            de,df,dw = dsf_correction(current,pair)
            kinetic = np.einsum('i,ij,ik->jk',np.asarray(state.masses),a[:,4:7],a[:,4:7])
            pressure = (np.asarray(result.virial)+np.array([kinetic[i,j] for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]))/cell.volume
            corrected = np.maximum(corrected,[abs(result.energy-t[1]-de),
                np.max(abs(np.asarray(result.forces)-a[:,7:10]-df)),np.max(abs(pressure-t[5:11]-dw/cell.volume))])
    checked = maximum[[0,1,4,6,7]] if dsf else maximum
    if np.max(checked) > 2e-9 or np.max(corrected) > 2e-9:
        raise AssertionError((name,bath,maximum))
    path = args.out/(name+'-'+bath+'.npz')
    save_checkpoint(path,frames[2])
    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
        for key in ('positions','velocities','forces','npt_rates'):
            if getattr(a,key) is not None:
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
    pairs = list(image_pairs(state,pair.cutoff))
    result = dict(case=name,ensemble=bath,particles=len(state.ids),frames=len(frames),
        image_pairs=len(pairs),self_image_pairs=sum(i == j for i,j,d,r in pairs),exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_kinetic_energy','max_pressure',
                    'max_lengths','max_tilts'),map(float,maximum))))
    if dsf:
        result.update(dsf_corrected_same_state_energy=float(corrected[0]),
            dsf_corrected_same_state_force=float(corrected[1]),dsf_corrected_same_state_pressure=float(corrected[2]),
            convention='Raw trajectory errors retained. Separate same-source-state check adds exact-erfc minus source-polynomial differences to source energy, force and virial; cutoff shifts and self term already use exact erfc.')
    print(json.dumps(result),flush=True)
    return result


def analytic():
    pair = LennardJones(cutoff=1.5)
    state = State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.2,)*3))
    result = evaluate(state,[PeriodicImages(pair)],virial=True)
    t,c = (1./1.2)**6,(1./1.5)**6
    expected_energy = 3.*(4*t*(t-1.)-4*c*(c-1.))
    expected_virial = 24.*t*(2*t-1.)
    errors = dict(one_particle_energy_error=abs(result.energy-expected_energy),
        one_particle_virial_error=max(abs(v-expected_virial) for v in result.virial[:3]),
        one_particle_max_force=max(abs(v) for row in result.forces for v in row))
    if max(errors.values()) > 1e-13:
        raise AssertionError(errors)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    for label,pair in models():
        for kind in ('orthogonal','tilted','slab','wire','tilted_slab','self'):
            for bath in ('nve','nvt'):
                records.append(compare(label+'-'+kind,system(kind),pair,args,bath))
        if label in ('lj-energy','coulomb-dsf','morse-force_shift'):
            for kind in ('orthogonal','slab'):
                records.append(compare(label+'-'+kind,system(kind),pair,args,'npt'))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,analytic=analytic(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial',
        conventions='All images strictly within finite pair cutoffs. Half of the nonzero self lattice contributes energy and cell virial; self-image center force is identically zero. Source image counting requires no corrections. DSF raw trajectory differences are retained; separate same-state comparisons correct its source interior erfc polynomial to the native exact function, leaving exact source cutoff shifts/self term intact. Native uses reciprocal-face integer bounds, including skew and partial periodicity. LJ/mixtures, Class II and Coulomb use their source styles; source Lepton supplies explicit quadratic/force-shift formulas and the analytic polynomial underlying the table controls. No tail correction. Molecular image-resolved exclusions and noncentral/many-body lattice sums are outside this wrapper. Reference and native MTK are disabled for selected xy pressure controls.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

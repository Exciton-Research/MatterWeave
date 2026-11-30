"""Matched Ewald/PPPM slabs, independent correction and exact continuations."""

import argparse
from dataclasses import replace
import json
from math import erfc, exp, fsum, pi, sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import AxisNPT, Cell, Ewald, NoseHoover, PPPM, SpecialBonds, State, evaluate, pressure_tensor
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart, save_checkpoint
from matterweave.neighbors import neighbor_pairs
from benchmarks.native_physics import reference


def system(charged=False, tilted=False):
    return State(range(4), (1.,2.,1.,1.5),
        ((1.,1.8,.3),(1.1,1.,1.),(2.2,1.1,1.5),(2.4,1.9,2.7)),
        ((.01,0.,0.),(0.,.01,0.),(0.,0.,.01),(-.01,0.,0.)),
        Cell((8.,7.,3.),(.6 if tilted else 0.,0.,0.),(True,True,False)),
        types=(1,2,1,3),charges=(1.,-1.,.5,.25 if charged else -.5))


def source_correction(s, p):
    """Exact-library versus source polynomial, plus omitted source cell work."""
    de, df, dw = 0., np.zeros((len(s.ids),3)), np.zeros(6)
    for i,j,delta,squared in neighbor_pairs(s,p.cutoff):
        r = sqrt(squared)
        x = p.alpha*r
        t = 1./(1.+.3275911*x)
        approximate = t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-x*x)
        difference = erfc(x)-approximate
        charge = s.charges[i]*s.charges[j]/p.dielectric
        de += charge*difference/r
        radial = charge*(difference+(2./sqrt(pi)-1.12837917)*x*exp(-x*x))/squared
        force = radial*np.asarray(delta)/r
        df[i] += force
        df[j] -= force
        dw += [delta[a]*force[b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
    q = fsum(s.charges)
    m = fsum(qi*x[2] for qi,x in zip(s.charges,s.positions))
    m2 = fsum(qi*x[2]**2 for qi,x in zip(s.charges,s.positions))
    volume = s.cell.volume*p.slab_factor
    slab = 2*pi/(volume*p.dielectric)*(m*m-q*m2-q*q*(s.cell.lengths[2]*p.slab_factor)**2/12)
    background = -pi*q*q/(2*p.alpha*p.alpha*volume*p.dielectric)
    dw[:3] += (background+slab,background+slab,background-slab)
    return de,df,dw


def continuation(args, label, frames):
    middle = (len(frames)-1)//2
    path = args.out/(label+'.npz')
    save_checkpoint(path,frames[middle])
    continued = list(restart(path,steps=len(frames)-1-middle,pressure=True))
    if len(continued) != len(frames)-middle:
        raise AssertionError('restart frame count')
    for a,b in zip(continued,frames[middle:]):
        for key in ('positions','velocities','forces','npt_rates'):
            if getattr(a,key) is not None:
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        for key in ('potential_energy','kinetic_energy','pressure_tensor','extended_energy'):
            if getattr(a,key) != getattr(b,key):
                raise AssertionError((label,key))
    return True


def compare(args, label, s, p, bath=None, steps=0):
    fixes, options = [], {}
    if bath == 'nvt':
        options = dict(nvt=NoseHoover(.02,.2))
        fixes = ['unfix integrate','fix integrate all nvt temp .02 .02 .2 tchain 1',
                 'fix_modify integrate temp full']
    commands = [f'pair_style coul/long {p.cutoff}', 'pair_coeff * *', 'pair_modify table 0',
        f'dielectric {p.dielectric}', 'kspace_style ewald 1e-13',
        f'kspace_modify gewald {p.alpha} kmax/ewald 16 16 16 slab {p.slab_factor}']
    topology,extra = {},{}
    if p.special_bonds is not None:
        topology = dict(bonds=[(*row,1) for row in p.special_bonds.bonds])
        commands += ['bond_style harmonic','bond_coeff * 0 1']
        extra = dict(special='special_bonds lj/coul '+' '.join(map(str,p.special_bonds.coul)))
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = reference(Path(tmp),args.lmp,s,topology,commands,.0001,steps,
                                      fixes=fixes,record_cells=True,**extra)
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        charges=s.charges,potentials=[p],dt=.0001,steps=steps,pressure=True,**options))
    raw,corrected = np.zeros(6),np.zeros(3)
    for f,t,a,cell in zip(frames,thermo,atoms,cells):
        raw = np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])), np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),
            abs(f.kinetic_energy-t[2]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
        source = replace(s,positions=a[:,1:4],velocities=a[:,4:7],cell=cell)
        r = evaluate(source,[p],virial=True)
        de,df,dw = source_correction(source,p)
        corrected = np.maximum(corrected,[abs(r.energy-t[1]-de),
            np.max(abs(np.asarray(r.forces)-a[:,7:10]-df)),
            np.max(abs(np.asarray(pressure_tensor(source,r))-t[5:11]-dw/cell.volume))])
    tolerance = 3e-7 if type(p) is PPPM else 3e-12
    if np.max(corrected) > tolerance or np.max(raw[:2]) > 2e-7:
        raise AssertionError((label,raw,corrected))
    row = dict(case=label,solver=type(p).__name__,ensemble=bath or 'static',frames=len(frames),
        charged=p.neutralizing_background,tilted=bool(s.cell.tilts[0]),slab_factor=p.slab_factor,
        **dict(zip(('raw_position','raw_velocity','raw_force','raw_energy','raw_kinetic','raw_pressure'),map(float,raw))),
        corrected_energy=float(corrected[0]),corrected_force=float(corrected[1]),corrected_pressure=float(corrected[2]))
    if steps:
        row['exact_restart'] = continuation(args,label,frames)
    if isinstance(p,PPPM):
        row.update(mesh=p.mesh,order=p.order,differentiation=p.differentiation)
    if p.special_bonds:
        row['coul_weights'] = p.special_bonds.coul
    print(json.dumps(row),flush=True)
    return row


def native_checks(args):
    records = []
    for name,p in (('direct',Ewald(cutoff=2.5,alpha=.7,kmax=12,slab_factor=3.)),
                   ('mesh',PPPM(cutoff=2.5,alpha=.7,mesh=(32,32,48),order=8,slab_factor=3.))):
        s = system()
        options = dict(masses=s.masses,types=s.types,charges=s.charges,potentials=[p],pressure=True)
        frames = list(periodic_md(s.positions,s.velocities,s.cell,dt=.0001,steps=8,
            npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy'),**options))
        if any(f.settings.box[2] != 3. for f in frames):
            raise AssertionError('slab pressure control changed z')
        exact = continuation(args,name+'-xy-pressure',frames)
        drift = []
        for dt,steps in ((.002,20),(.001,40)):
            energies = [f.potential_energy+f.kinetic_energy for f in
                periodic_md(s.positions,s.velocities,s.cell,dt=dt,steps=steps,**options)]
            drift.append(max(abs(e-energies[0]) for e in energies))
        if drift[1] > drift[0]/3.5:
            raise AssertionError((name,'NVE convergence',drift))
        records.append(dict(solver=name,exact_xy_pressure_restart=exact,
                            nve_timesteps=(.002,.001),nve_energy_drifts=drift))
    # A two-site slab isolates the independently known neutral correction.
    s = State((0,1),(1.,1.),((1.,1.,1.),(2.,2.,2.)),((0.,0.,0.),)*2,
              Cell((8.,8.,4.),periodic=(True,True,False)),charges=(1.,-1.))
    p = Ewald(cutoff=2.5,alpha=.7,kmax=12,slab_factor=3.)
    padded = replace(s,cell=Cell((8.,8.,12.)))
    slab = evaluate(s,[p],virial=True)
    base = evaluate(padded,[replace(p,slab_factor=None)],virial=True)
    c = 2*pi/(8*8*12)
    error = abs(slab.energy-base.energy-c)
    if error > 2e-15:
        raise AssertionError('analytic slab correction')
    np.testing.assert_allclose(np.asarray(slab.forces)-base.forces,((0,0,2*c),(0,0,-2*c)),atol=2e-15,rtol=0.)
    return dict(dynamics=records,analytic_two_site_energy_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    for charged in (False,True):
        for tilted in (False,True):
            s = system(charged,tilted)
            label = ('charged' if charged else 'neutral')+('-xy-tilt' if tilted else '-orthogonal')
            for factor in (2.,3.,4.):
                p = Ewald(cutoff=2.5,alpha=.7,kmax=16,dielectric=2.,
                          slab_factor=factor,neutralizing_background=charged)
                records.append(compare(args,f'{label}-ewald-{factor:g}',s,p))
            for mode in ('analytic','ik'):
                p = PPPM(cutoff=2.5,alpha=.7,mesh=(32,32,48),order=8,dielectric=2.,
                         slab_factor=3.,neutralizing_background=charged,differentiation=mode)
                records.append(compare(args,label+'-mesh-'+mode,s,p))
    for tilted in (False,True):
        s = system(tilted=tilted)
        for name,p in (('ewald',Ewald(cutoff=2.5,alpha=.7,kmax=12,slab_factor=3.)),
                       ('mesh',PPPM(cutoff=2.5,alpha=.7,mesh=(24,24,32),order=8,slab_factor=3.))):
            for bath in ('nve','nvt'):
                label = name+('-xy-tilt' if tilted else '-orthogonal')+'-'+bath
                records.append(compare(args,label,s,p,bath=bath,steps=6))
        special = SpecialBonds(((0,1),(1,2),(2,3)),lj=(1.,)*3,coul=(0.,.5,1.))
        p = Ewald(cutoff=2.5,alpha=.7,kmax=12,slab_factor=3.,special_bonds=special)
        records.append(compare(args,'excluded'+('-xy-tilt' if tilted else '-orthogonal'),s,p))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,
        native=native_checks(args),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial KSPACE',
        conventions='Source direct Ewald is used for both native solvers. Raw differences are retained. '
            'Corrected same-state differences account for the coul/long erfc polynomial and rounded Gaussian prefactor, '
            'the background diagonal virial and the slab energy cell-work tensor omitted by source. '
            'Native pressure uses physical volume. Source piston trajectories are not compared because '
            'their pressure omits those energy derivatives. Grid, splitting, reciprocal and vacuum ranges '
            'are explicit convergence parameters, not an automatic accuracy request.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

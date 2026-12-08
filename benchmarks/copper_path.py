#!/usr/bin/env python3
"""Collect the frozen copper convergence and reverse-path follow-up."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_confirmation as original
from benchmarks.copper_confirmation_analysis import verify_case
from benchmarks.copper_temperature import snapshot, strain_state
from benchmarks.native_physics import write_data
from benchmarks.native_physics import reference
from benchmarks.copper_momentum import zero_momentum_state, FIELDS as GATE_FIELDS
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import EAM, IsotropicNPT, Langevin, NoseHoover
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint, restart
from matterweave.trajectory import write_dump_frame

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'benchmarks/protocols/copper-path-protocol.json'
BASELINE = ROOT/'benchmarks/results/copper-confirmation'
HELPERS = ('benchmarks/copper_confirmation.py', 'benchmarks/copper_confirmation_analysis.py',
           'benchmarks/copper_momentum.py',
           *original.HELPERS)


def root_name(side, target, replica):
    return f'cu-confirm-{4*side**3}-T{target}-r{replica}'


def cases(p):
    result = []
    parents = {(r['side'], r['target'], r['replica']): r for r in original.roots(p['baseline_settings'])}
    for variant in p['variants']:
        for side in p['convergence']['npt_sides']:
            for target in p['convergence']['npt_temperatures']:
                for replica in range(p['replicas']):
                    old = parents[side, target, replica]
                    result.append(dict(old, phase='primary', campaign='convergence', variant=variant['name'],
                        model='u3', ensemble='NPT', baseline_case=old['name'],
                        name=f"cu-path-{variant['name']}-N{4*side**3}-T{target}-r{replica}-NPT"))
        for side, target, mode in p['convergence']['strain_conditions']:
            for replica in range(p['replicas']):
                parent = parents[side, target, replica]
                for sign in (-1, 1):
                    h = sign*p['path']['strain']
                    old = f"{parent['name']}-{mode}-{h:+g}"
                    result.append(dict(parent, phase='primary', campaign='convergence', variant=variant['name'],
                        model='u3', ensemble='NVT', parent_archive='baseline', root_name=parent['name'],
                        reference='own_npt_volume', reference_temperature=target, mode=mode, amount=h,
                        bath_seed=parent['seed']+900000, baseline_case=old,
                        name=f"cu-path-{variant['name']}-N{4*side**3}-T{target}-r{replica}-{mode}-{h:+g}"))
    # Complete the missing corner and directly measure all four unstrained states.
    for target in (300, 600):
        for replica in range(p['replicas']):
            parent = parents[6, target, replica]
            if target == 600:
                result.extend(branches(parent, 'baseline', 'primary', 'reverse', p['path']['reverse_modes'], p,
                                       include_own=False, include_stress=False))
            result.extend(branches(parent, 'baseline', 'primary', 'stress', (), p, include_stress=True))
    for campaign in p['robustness']:
        for target_index, target in enumerate((300, 600)):
            for replica in range(p['replicas']):
                side = campaign['side']
                parent = dict(side=side, particles=4*side**3, target=target, replica=replica,
                    seed=campaign['seed_base']+100000*target_index+replica,
                    campaign=campaign['name'], model=campaign['model'], ensemble='NPT', phase='robust_roots',
                    name=f"cu-path-{campaign['name']}-N{4*side**3}-T{target}-r{replica}-NPT")
                result.append(parent)
                result.extend(branches(parent, 'current', 'robust_branches', campaign['name'],
                                       p['path']['new_campaign_modes'], p, include_stress=True))
    return result


def branches(parent, archive, phase, campaign, modes, p, include_own=True, include_stress=True):
    result = []
    reference_temperature = parent['target']
    for target in (300, 600):
        own = target == reference_temperature
        reference = 'own_npt_volume' if own else ('cold_npt_volume' if target == 600 else 'warm_npt_volume')
        base = dict(parent, parent_archive=archive, phase=phase, campaign=campaign, model=parent.get('model', 'u3'),
                    ensemble='NVT', root_name=parent['name'], reference_temperature=reference_temperature,
                    reference=reference, target=target)
        if not own or include_own:
            for mode in modes:
                for sign in (-1, 1):
                    h = sign*p['path']['strain']
                    result.append(dict(base, response='strain', mode=mode, amount=h,
                        bath_seed=parent['seed']+(900000 if own else p['path']['cross_bath_offset']),
                        name=f'cu-path-{campaign}-N{parent["particles"]}-T{target}-r{parent["replica"]}-{mode}-{h:+g}'+
                             (f'-V{reference_temperature}' if campaign != 'reverse' else '')))
        if include_stress:
            result.append(dict(base, response='prestress', mode='isotropic', amount=0.,
                bath_seed=parent['seed']+p['path']['prestress_bath_offset']+(10000 if not own else 0),
                name=f'cu-path-{campaign}-N{parent["particles"]}-T{target}-V{reference_temperature}-r{parent["replica"]}'))
    return result


def settings(case, p):
    s = json.loads(json.dumps(p['baseline_settings']))
    if case['campaign'] == 'convergence':
        v = next(r for r in p['variants'] if r['name'] == case['variant'])
        s['dt_ps'] = v['dt_ps']; s['npt']['tdamp_ps'] = v['damping_ps']
        s['nvt']['langevin_damp_ps'] = v['damping_ps']
        for ensemble in ('npt', 'nvt'):
            s[ensemble].update(duration_ps=p['convergence'][ensemble+'_duration_ps'],
                               discard_ps=p['convergence'][ensemble+'_discard_ps'])
    s['recordings']['cases'] = p['recordings']
    return s


def load_model(path, spec):
    model = EAM.from_funcfl(path, element='Cu') if spec['format'] == 'funcfl' else EAM.from_setfl(path)
    return replace(model, array_backend='numpy', skin=.3)


def pair_commands(potential, spec):
    return (['pair_style eam', f'pair_coeff * * "{potential}"'] if spec['format'] == 'funcfl' else
            ['pair_style eam/alloy', f'pair_coeff * * "{potential}" Cu'])


def native(folder, state, model, case, s, model_name):
    dt = s['dt_ps']; ensemble = case['ensemble']; params = s[ensemble.lower()]
    options = dict(npt=IsotropicNPT(case['target']*s['units']['kb_eV_per_K'], 0., params['tdamp_ps'], params['pdamp_ps'],
        tchain=3, pchain=3, extra_dof=3)) if ensemble == 'NPT' else dict(
        thermostat=Langevin(case['target']*s['units']['kb_eV_per_K'], params['langevin_damp_ps'],
                            case['bath_seed'], zero=True, extra_dof=3))
    metadata = original.metadata(case, s, ensemble)
    metadata.update(model=model_name, note=f'Classical {model_name}; conditional zero-momentum ensemble; no equilibration certificate.')
    write_json(folder/'run.json', metadata)
    steps = round(params['duration_ps']/dt); observe = round(s['observation_ps']/dt)
    recording = case['name'] in s['recordings']['cases']; stride = round(s['trajectory_ps']/dt)
    start = time.perf_counter()
    with gzip.open(folder/'energies.csv.gz', 'wt', newline='', encoding='ascii') as stream:
        writer = csv.writer(stream, lineterminator='\n'); writer.writerow(original.FIELDS)
        dump = gzip.open(folder/'trajectory.dump.gz', 'wt', encoding='ascii') if recording else None
        try:
            for frame in periodic_md(state.positions, state.velocities, state.cell, masses=state.masses, types=state.types,
                                    potentials=(model,), dt=dt, steps=steps, pressure=True, **options):
                if frame.step % observe == 0:writer.writerow(original.native_row(frame, case, s))
                if dump and frame.step % stride == 0:write_dump_frame(dump, frame, frame.forces, frame.settings.box)
        finally:
            if dump:dump.close()
    elapsed = time.perf_counter()-start
    save_checkpoint(folder/'checkpoint.npz', frame)
    metadata.update(status='completed', elapsed_seconds=elapsed); write_json(folder/'run.json', metadata)
    return snapshot(frame), elapsed


def source(folder, state, case, s, lmp, potential, spec):
    folder.mkdir(parents=True, exist_ok=False)
    write_data(folder/'system.data', replace(state, masses=(63.55,)*len(state.ids)), {})
    dt = s['dt_ps']; params = s[case['ensemble'].lower()]; units = s['units']
    if case['ensemble'] == 'NPT':
        fixes = [f"fix bath all npt temp {case['target']} {case['target']} {params['tdamp_ps']} iso 0 0 {params['pdamp_ps']} tchain 3 pchain 3 mtk yes fixedpoint 0 0 0", 'fix_modify bath temp full press tensor']
    else:
        fixes = ['fix move all nve', f"fix bath all langevin {case['target']} {case['target']} {params['langevin_damp_ps']} {case['bath_seed']} zero yes"]
    columns = 'step pe ke etotal c_completed_temp c_completed_pressure vol lx ly lz '+\
              ' '.join(f'c_completed_pressure[{i}]' for i in range(1, 7))+' c_velocity_sum[1] c_velocity_sum[2] c_velocity_sum[3]'
    commands = ['units metal', 'atom_style full', 'boundary p p p', 'atom_modify sort 0 0', 'read_data system.data',
        *pair_commands(potential, spec), 'neighbor .3 bin', 'neigh_modify every 1 delay 0 check yes',
        'compute full all temp', 'compute_modify full extra/dof 3', 'compute tensor all pressure full', *fixes,
        'compute completed_temp all temp', 'compute_modify completed_temp extra/dof 3',
        'compute completed_pressure all pressure completed_temp', 'compute velocity_sum all reduce sum vx vy vz',
        f'timestep {dt}', 'thermo_style custom '+columns, 'thermo_modify norm no format float %.17g',
        f"thermo {round(s['observation_ps']/dt)}", f"run {round(params['duration_ps']/dt)}"]
    (folder/'in.run').write_text('\n'.join(commands)+'\n', encoding='ascii'); start = time.perf_counter()
    run = subprocess.run([str(lmp), '-in', 'in.run', '-log', 'none'], cwd=folder, capture_output=True, text=True, timeout=1800)
    (folder/'screen.txt').write_text(run.stdout+run.stderr, encoding='ascii')
    if run.returncode:raise RuntimeError(run.stdout[-3000:]+run.stderr)
    rows, reading = [], False; n = case['particles']; g = 3*n-3
    mass = 63.55*units['amu_to_eV_ps2_per_A2']
    for line in run.stdout.splitlines():
        fields = line.split()
        if fields[:4] == ['Step', 'PotEng', 'KinEng', 'TotEng']:reading = True
        elif fields[:2] == ['Loop', 'time']:reading = False
        elif reading and len(fields) == 19 and fields[0].isdigit():
            a = list(map(float, fields)); step, pe, ke, total, temperature, pressure, volume = a[:7]
            momentum = np.asarray(a[16:19])*mass; com = float(momentum@momentum)/(2*n*mass)
            if abs(temperature-2*ke/(g*units['kb_eV_per_K'])) > 1e-7:raise ValueError('source thermal count differs')
            tensor = np.asarray(a[10:16])/units['lammps_bar_per_eV_per_A3']*units['GPa_per_eV_per_A3']
            rows.append((int(step), pe, ke, total, temperature, 2*(ke-com)/(g*units['kb_eV_per_K']),
                2*ke/(3*n*units['kb_eV_per_K']), pressure/units['lammps_bar_per_eV_per_A3']*units['GPa_per_eV_per_A3'],
                volume**(1/3)/case['side'], volume, *tensor, com/ke if ke else 0., *momentum))
    if len(rows) != round(params['duration_ps']/s['observation_ps'])+1:raise ValueError('source observations incomplete')
    if not np.isfinite(np.asarray(rows)).all():raise ValueError('source produced nonfinite observations')
    with gzip.open(folder/'energies.csv.gz', 'wt', newline='', encoding='ascii') as stream:
        writer = csv.writer(stream, lineterminator='\n'); writer.writerow(original.FIELDS); writer.writerows(rows)
    return time.perf_counter()-start


def job(out, baseline, potentials, p, case, lmp):
    out, baseline = Path(out), Path(baseline); folder = out/'raw'/case['name']
    if (folder/'complete.json').exists():return verify_case(folder)
    folder.mkdir(parents=True, exist_ok=False); s = settings(case, p)
    spec = p['models'][case['model']]; potential = Path(potentials)/spec['file']; model = load_model(potential, spec)
    parent_digest = None
    if case['ensemble'] == 'NPT':
        state = original.initial(case, s)
    else:
        parent = (baseline if case['parent_archive'] == 'baseline' else out)/'raw'/case['root_name']
        verify_case(parent); parent_digest = digest(parent/'complete.json')
        state = strain_state(parent, case, case['mode'], case['amount'])
        state = replace(state, velocities=np.asarray(state.velocities)*np.sqrt(case['target']/case['reference_temperature']), removed_dof=3)
    final, elapsed = native(folder, state, model, case, s, spec['file'])
    if case['ensemble'] == 'NPT':
        with gzip.open(folder/'energies.csv.gz', 'rt') as stream:rows = list(csv.DictReader(stream))
        selected = [float(r['lattice']) for r in rows if s['npt']['discard_ps'] <= int(r['step'])*s['dt_ps'] < s['npt']['duration_ps']]
        np.savez_compressed(folder/'branch-state.npz', positions=final.positions, velocities=final.velocities,
                            lengths=final.cell.lengths, mean_lattice=float(np.mean(selected)))
    seconds = source(folder/'lammps', state, case, s, lmp, potential, spec)
    prefix = None
    if case.get('variant') == 'long2':
        prefix = {}
        for engine, relative in (('native', 'energies.csv.gz'), ('lammps', 'lammps/energies.csv.gz')):
            with gzip.open(baseline/'raw'/case['baseline_case']/relative, 'rt') as stream:a = np.asarray([list(map(float, row)) for row in list(csv.reader(stream))[1:]])
            with gzip.open(folder/relative, 'rt') as stream:b = np.asarray([list(map(float, row)) for row in list(csv.reader(stream))[1:]])[:len(a)]
            prefix[engine] = dict(exact=bool(np.array_equal(a, b)), maximum_absolute_difference=float(np.max(abs(a-b))))
        if not prefix['native']['exact']:raise ValueError('long2 native prefix differs from original phase')
    record = dict(case, status='completed', native_seconds=elapsed, source_seconds=seconds, parent_sha256=parent_digest,
        prefix=prefix, sha256={str(f.relative_to(folder)):digest(f) for f in sorted(folder.rglob('*')) if f.is_file()})
    write_json(folder/'complete.json', record); return record


def collect(phase, out, baseline, potentials, lmp, workers, resume=False):
    p = json.loads(PROTOCOL.read_text())
    dependencies = {str(f.relative_to(ROOT)):digest(f) for f in (PROTOCOL, Path(__file__), *(ROOT/h for h in HELPERS))}
    runtime = {str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'matterweave').glob('*.py'))}
    for name in (*dependencies, *runtime):
        if subprocess.check_output(['git', 'show', 'HEAD:'+name], cwd=ROOT) != (ROOT/name).read_bytes():
            raise ValueError('commit collector, protocol, helpers and runtime before collection: '+name)
    for name, expected in p['baseline'].items():
        if digest(baseline/name) != expected:raise ValueError('baseline differs: '+name)
    for spec in p['models'].values():
        if digest(potentials/spec['file']) != spec['sha256']:raise ValueError('potential differs')
    stamp = dict(dependencies=dependencies, runtime_sha256=runtime, baseline=p['baseline'],
                 lammps_sha256=digest(lmp), settings=p)
    if not out.exists():
        out.mkdir(parents=True); write_json(out/'environment.json', dict(stamp, environment=provenance(),
            lammps_version=subprocess.check_output([str(lmp), '-h'], text=True).splitlines()[1]))
    elif not resume:raise ValueError('use fresh output or explicit resume')
    saved = json.loads((out/'environment.json').read_text())
    if any(saved[k] != v for k,v in stamp.items()):raise ValueError('follow-up definitions changed')
    selected = [c for c in cases(p) if c['phase'] == phase]; results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, str(out), str(baseline), str(potentials), p, c, str(lmp)):c for c in sorted(selected, key=lambda c:-c['particles'])}
        for future in as_completed(futures):
            c = futures[future]
            try:r = future.result()
            except Exception as exc:
                r = dict(c, status='failed', error=str(exc)); write_json(out/(c['name']+'-failure.json'), r)
            results.append(r); print(json.dumps(dict(name=r['name'],status=r['status'],error=r.get('error'))),flush=True)
    write_json(out/(phase+'-collection.json'), dict(planned=len(selected),failed=sum(r['status']!='completed' for r in results),cases=results))
    if any(r['status']!='completed' for r in results):raise ValueError('failed cases retained')


def gate(out, potentials, lmp, p, campaign, target, ensemble):
    side = campaign['side']; spec = p['models'][campaign['model']]
    potential = Path(potentials)/spec['file']
    folder = Path(out)/f"{campaign['name']}-T{target}-{ensemble}"
    folder.mkdir(parents=True, exist_ok=False)
    state = zero_momentum_state(side, target, 487113+1000*side+target,
        mode='simple_xy_shear' if ensemble=='NVT' else 'base', amount=.005 if ensemble=='NVT' else 0.)
    model = load_model(potential, spec)
    control = (IsotropicNPT(target*8.617343e-5,0.,.1,1.,tchain=3,pchain=3,extra_dof=3)
               if ensemble=='NPT' else NoseHoover(target*8.617343e-5,.1,tchain=3,extra_dof=3))
    extra = ' iso 0 0 1 pchain 3 mtk yes fixedpoint 0 0 0' if ensemble=='NPT' else ''
    fixes = ['unfix integrate',f'fix bath all {ensemble.lower()} temp {target} {target} .1 tchain 3'+extra,
             'fix_modify bath temp full'+(' press tensor' if ensemble=='NPT' else '')]
    source_dir=folder/'lammps';source_dir.mkdir()
    thermo,coordinates,boxes=reference(source_dir,str(lmp),replace(state,masses=(63.55,)*len(state.ids)),{},
        pair_commands(potential,spec),.002,80,fixes=fixes,units='metal',independent_thermo=True,record_boxes=True,extra_dof=3)
    frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        potentials=(model,),dt=.002,steps=80,pressure=True,**{ensemble.lower():control}))
    errors=np.zeros(7);momentum=0.
    for f,t,x,b in zip(frames,thermo,coordinates,boxes,strict=True):
        errors=np.maximum(errors,(np.max(abs(f.positions-x[:,1:4])),np.max(abs(f.velocities-x[:,4:7])),
            np.max(abs(f.forces-x[:,7:10])),np.max(abs(f.settings.box-b)),abs(f.potential_energy-t[1]),
            abs(f.kinetic_energy-t[2]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]/1602176.5))))
        momentum=max(momentum,float(np.max(abs(np.sum(f.velocities*np.asarray(state.masses)[:,None],axis=0)))))
    save_checkpoint(folder/'checkpoint.npz',frames[37])
    for a,b in zip(restart(folder/'checkpoint.npz',steps=43,pressure=True),frames[37:],strict=True):
        for field in ('positions','velocities','forces'):
            if not np.array_equal(getattr(a,field),getattr(b,field)):raise ValueError('gate restart differs')
        if a.chain_state!=b.chain_state:raise ValueError('gate chain phase differs')
    result=dict(campaign=campaign['name'],model=spec['file'],particles=len(state.ids),target=target,ensemble=ensemble,
        errors=dict(zip(GATE_FIELDS,errors.tolist())),momentum=momentum,exact_restart=True,
        passed=bool(max(errors)<=1e-8 and momentum<=1e-10))
    write_json(folder/'comparison.json',result)
    if not result['passed']:raise ValueError('source comparison failed: '+str(result))
    return result


def gates(out,potentials,lmp,workers):
    p=json.loads(PROTOCOL.read_text());out.mkdir(parents=True,exist_ok=False)
    for spec in p['models'].values():
        if digest(potentials/spec['file'])!=spec['sha256']:raise ValueError('gate potential differs')
    write_json(out/'environment.json',dict(protocol_sha256=digest(PROTOCOL),program_sha256=digest(__file__),
        lammps_sha256=digest(lmp),environment=provenance(),
        runtime_sha256={str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'matterweave').glob('*.py'))}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(gate,str(out),str(potentials),str(lmp),p,c,t,e)
                 for c in p['robustness'] for t in (300,600) for e in ('NPT','NVT')]
        rows=[f.result() for f in as_completed(futures)]
    write_json(out/'results.json',dict(passed=all(r['passed'] for r in rows),cases=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('gates', 'primary', 'robust_roots', 'robust_branches'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--potentials', type=Path, default=lammps_potentials())
    parser.add_argument('--lmp', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    if a.phase=='gates':gates(a.out.resolve(),a.potentials.resolve(),a.lmp.resolve(),a.workers)
    else:collect(a.phase,a.out.resolve(),a.baseline.resolve(),a.potentials.resolve(),a.lmp.resolve(),a.workers,a.resume)

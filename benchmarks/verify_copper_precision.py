#!/usr/bin/env python3
"""Decode retained source records and check independent parent statistics.

The raw decoder uses printed compute names, rather than the producer's column
indices. Statistical checks use Python scalar sums and independent cold/warm
variances, rather than the analysis helper's matrix transformations.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

from benchmarks import copper_precision as main
from benchmarks import copper_native_precision as companion
from benchmarks.research_followup import digest, write_json

FIELDS=('step','elapsed_ps','potential','kinetic','temperature','volume',
    'pxx','pyy','pzz','pxy','pxz','pyz','wxy','wyy')
COMPONENTS=('nonlinear_density','remaining_regular','cutoff_boundary','fluctuation')
WEIGHTS=dict(temperature_at_cold_volume=(-1,1,0,0),volume_at_warm_temperature=(0,-1,1,0),
    volume_at_cold_temperature=(-1,0,0,1),temperature_at_warm_volume=(0,0,1,-1),
    total=(-1,0,1,0),interaction=(1,-1,1,-1))


def source_rows(path,dt,units):
    labels=None; reading=False
    with gzip.open(path,'rt',encoding='ascii') as stream:
        for line in stream:
            fields=line.split()
            if fields[:3]==['Step','PotEng','KinEng']:
                labels=fields; reading=True
            elif fields[:2]==['Loop','time']: reading=False
            elif reading and fields and fields[0].isdigit():
                if len(fields)!=len(labels): raise ValueError('Incomplete printed source row')
                raw=dict(zip(labels,map(float,fields)))
                if not all(math.isfinite(v) for v in raw.values()): raise ValueError('Nonfinite source record')
                step=raw['Step']; volume=raw['Volume']; bar=units['lammps_bar_per_eV_per_A3']
                values=dict(step=step,elapsed_ps=step*dt,potential=raw['PotEng'],kinetic=raw['KinEng'],
                    temperature=raw['c_completed_temp'],volume=volume)
                for index,name in enumerate(('pxx','pyy','pzz','pxy','pxz','pyz'),1):
                    values[name]=(raw[f'c_completed_pressure[{index}]']/bar)*units['GPa_per_eV_per_A3']
                values['wxy']=(raw['c_potential[4]']/bar)*volume
                values['wyy']=(raw['c_potential[2]']/bar)*volume
                yield values


def verify_coordinates(folder,case,settings):
    path=folder/'coordinates.dump.gz'
    if not path.exists():
        if case['ensemble']=='NVT' and case['gamma']==0: raise ValueError('Missing source coordinate record')
        return None
    with np.load(folder/'configurations.npz',allow_pickle=False) as data:
        positions=data['positions']; steps=data['steps']; lengths=data['lengths']; elapsed=data['elapsed_ps']
    frames=round(settings['nvt']['duration_ps']/settings['configuration_ps'])+1
    if positions.shape!=(frames,case['particles'],3) or not np.array_equal(
            steps,np.arange(frames)*round(settings['configuration_ps']/settings['dt_ps'])):
        raise ValueError('Incomplete source coordinate grid')
    count=0; maximum=0.
    with gzip.open(path,'rt',encoding='ascii') as stream:
        while True:
            line=stream.readline()
            if not line: break
            if line.strip()!='ITEM: TIMESTEP': raise ValueError('Invalid source trajectory header')
            step=int(stream.readline())
            if stream.readline().strip()!='ITEM: NUMBER OF ATOMS': raise ValueError('Missing atom count')
            n=int(stream.readline())
            if n!=case['particles'] or stream.readline().strip()!='ITEM: BOX BOUNDS pp pp pp':
                raise ValueError('Unstrained copper cell required')
            bounds=[tuple(map(float,stream.readline().split())) for _ in range(3)]
            box=[hi-lo for lo,hi in bounds]
            if not np.allclose(box,lengths,rtol=1e-14,atol=1e-12): raise ValueError('Source and array cell differ')
            labels=stream.readline().split()[2:]
            if set(labels)!={'id','type','xu','yu','zu'}: raise ValueError('Unexpected source coordinate columns')
            coordinates=np.empty((n,3)); identities=[]
            for _ in range(n):
                values=dict(zip(labels,stream.readline().split()))
                ident=int(values['id']); identities.append(ident)
                if not 1<=ident<=n or int(values['type'])!=1: raise ValueError('Invalid copper identity')
                coordinates[ident-1]=[float(values[k]) for k in ('xu','yu','zu')]
            if len(set(identities))!=n or count>=len(steps) or step!=steps[count]:
                raise ValueError('Coordinate identities or frame grid differ')
            if not np.isfinite(coordinates).all(): raise ValueError('Nonfinite source coordinates')
            maximum=max(maximum,float(np.max(abs(coordinates-positions[count]))))
            if elapsed[count]!=step*settings['dt_ps']: raise ValueError('Coordinate elapsed time differs')
            count+=1
    if count!=len(steps) or maximum!=0.: raise ValueError('Source coordinate decoding differs')
    return dict(frames=count,maximum_coordinate_difference_A=maximum)


def native_final(folder,case,settings,last):
    from matterweave import Cell
    from matterweave.checkpoint import restart
    frame=next(iter(restart(folder/'checkpoint.npz',steps=0,pressure=True)))
    cell=frame.settings.cell or Cell(frame.settings.box); units=settings['units']; n=case['particles']
    masses=np.broadcast_to(frame.settings.masses,n)
    kinetic=.5*math.fsum(float(m)*math.fsum(float(v)**2 for v in xyz) for m,xyz in zip(masses,frame.velocities))
    expected=dict(step=float(frame.step),elapsed_ps=frame.step*settings['dt_ps'],potential=frame.potential_energy,
        kinetic=kinetic,temperature=2*kinetic/((3*n-3)*units['kb_eV_per_K']),volume=cell.volume)
    for index,name in enumerate(('pxx','pyy','pzz','pxy','pxz','pyz')):
        expected[name]=float(frame.pressure_tensor[index])*units['GPa_per_eV_per_A3']
    for name,index,j in (('wxy',3,0),('wyy',1,1)):
        momentum=math.fsum(float(m)*float(v[j])*float(v[1]) for m,v in zip(masses,frame.velocities))
        expected[name]=float(frame.pressure_tensor[index])*cell.volume-momentum
    errors={key:abs(expected[key]-last[key]) for key in FIELDS}
    if max(errors.values())>1e-7: raise ValueError('Native final checkpoint differs from scalar endpoint')
    with np.load(folder/'configurations.npz',allow_pickle=False) as arrays:
        frames=round(settings['nvt']['duration_ps']/settings['configuration_ps'])+1
        if arrays['positions'].shape!=(frames,n,3) or not np.array_equal(
                arrays['steps'],np.arange(frames)*round(settings['configuration_ps']/settings['dt_ps'])):
            raise ValueError('Incomplete native coordinate grid')
        if not np.array_equal(arrays['positions'][-1],frame.positions) or int(arrays['steps'][-1])!=frame.step:
            raise ValueError('Native final checkpoint differs from saved coordinates')
    return dict(step=frame.step,maximum_field_difference=max(errors.values()),coordinates_exact=True)


def population_variance(values):
    values=list(values)
    center=math.fsum(values)/len(values)
    return math.fsum((x-center)**2 for x in values)/len(values)


def verify_estimators(rows,record,settings,windows):
    maximum=0.; checked=0; count=0
    for name,(start,end) in windows.items():
        selected=[r for r in rows if start<=r['elapsed_ps']<end]
        if len(selected)!=round((end-start)/settings['scalar_ps']): raise ValueError('Independent window count differs')
        for field in FIELDS[2:]:
            mean=math.fsum(r[field] for r in selected)/len(selected)
            maximum=max(maximum,abs(mean-record['scalar'][name]['means'][field])); checked+=1
        if 'kinetic_variance_ratio' in record['scalar'][name]:
            kbt=record['case']['target']*settings['units']['kb_eV_per_K']
            ratio=population_variance(r['kinetic'] for r in selected)/(.5*(3*record['case']['particles']-3)*kbt*kbt)
            maximum=max(maximum,abs(ratio-record['scalar'][name]['kinetic_variance_ratio'])); checked+=1
        if not record['observations']: continue
        observations=[r for r in record['observations'] if start<=r['elapsed_ps']<end]
        volume=rows[0]['volume']; conversion=settings['units']['GPa_per_eV_per_A3']/volume
        target=record['case']['target']; pressure=math.fsum(r['pyy'] for r in selected)/len(selected)
        def mean(key): return math.fsum(r[key] for r in observations)/len(observations)*conversion
        regular=mean('regular_eV'); density=mean('nonlinear_density'); remaining=mean('remaining_regular')
        boundary=math.fsum(r['cutoff_shell_eV']['0.003'] for r in observations)/len(observations)*conversion
        affine={route:math.fsum(r[key]['0.0001'] for r in observations)/len(observations)*conversion
            for route,key in (('energy','energy_curvature_eV'),('virial','virial_curvature_eV'))}
        affine['analytic']=regular+boundary
        for cadence,value in record['windows'][name].items():
            stride=round(float(cadence)/settings['scalar_ps'])
            virials=[r['wxy'] for r in selected[::stride]]
            fluct=-population_variance(virials)*conversion/(target*settings['units']['kb_eV_per_K'])
            expected=dict(fluctuation_GPa=fluct,normal_pressure_GPa=pressure,regular_GPa=regular,
                nonlinear_density_GPa=density,remaining_regular_GPa=remaining)
            for key,v in expected.items(): maximum=max(maximum,abs(value[key]-v)); checked+=1
            for route,a in affine.items():
                for key,v in dict(affine_GPa=a,total_GPa=a+fluct,green_GPa=a+fluct+pressure).items():
                    maximum=max(maximum,abs(value[route][key]-v)); checked+=1
            if value['configurations']!=len(observations) or value['virial_samples']!=len(virials):
                raise ValueError('Independent curvature observation count differs')
            count+=1
    if maximum>1e-9: raise ValueError('Independent scalar/response estimator differs: '+str(maximum))
    return dict(values_checked=checked,curvature_windows_checked=count,maximum_estimator_difference=maximum)


def verify_case(folder,case,settings,source,analysis_path=None,windows=None):
    folder=Path(folder); receipt=main.verify_case(folder)
    if receipt['case']!=case or not receipt['passed']: raise ValueError('Case identity differs')
    scalar=folder/'energies.csv.gz'; raw=source_rows(folder/'screen.txt.gz',settings['dt_ps'],settings['units']) if source else None
    maximum={key:0. for key in FIELDS}; count=0; lattice=[]; last=None; saved=[]
    duration=settings[case['ensemble'].lower()]['duration_ps']
    with gzip.open(scalar,'rt',encoding='ascii',newline='') as stream:
        reader=csv.DictReader(stream)
        if tuple(reader.fieldnames)!=FIELDS: raise ValueError('Recorded column names differ')
        for values in reader:
            row={key:float(values[key]) for key in FIELDS}
            if not all(map(math.isfinite,row.values())): raise ValueError('Nonfinite scalar data')
            if row['step']!=count*round(settings['scalar_ps']/settings['dt_ps']): raise ValueError('Scalar grid differs')
            if abs(row['elapsed_ps']-row['step']*settings['dt_ps'])>1e-10: raise ValueError('Scalar time differs')
            thermal=2*row['kinetic']/((3*case['particles']-3)*settings['units']['kb_eV_per_K'])
            if abs(thermal-row['temperature'])>1e-7: raise ValueError('Thermal degree convention differs')
            if raw is not None:
                decoded=next(raw,None)
                if decoded is None: raise ValueError('Printed source grid is incomplete')
                for key in FIELDS: maximum[key]=max(maximum[key],abs(row[key]-decoded[key]))
            if case['ensemble']=='NPT':
                lo,hi=settings['npt']['mean_window_ps']
                if lo<=row['elapsed_ps']<hi: lattice.append(row['volume']**(1/3)/case['side'])
            count+=1; last=row
            if analysis_path is not None: saved.append(row)
    if raw is not None and next(raw,None) is not None: raise ValueError('Printed source grid has extra rows')
    if count!=round(duration/settings['scalar_ps'])+1 or last['elapsed_ps']!=duration: raise ValueError('Fixed endpoint differs')
    if max(maximum.values())>1e-10: raise ValueError('Independent printed-source decoding differs')
    if lattice:
        if abs(statistics.fmean(lattice)-receipt['mean_lattice_A'])>1e-12: raise ValueError('Reference-cell averaging differs')
    for name,expected in receipt.get('original_compressed_sha256',{}).items():
        value=hashlib.sha256()
        with gzip.open(folder/(name+'.gz'),'rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''): value.update(block)
        if value.hexdigest()!=expected: raise ValueError('Original source bytes changed')
    coordinates=verify_coordinates(folder,case,settings) if source else None
    checkpoint=native_final(folder,case,settings,last) if not source else None
    estimates=verify_estimators(saved,json.loads(gzip.decompress(Path(analysis_path).read_bytes())),settings,windows) if analysis_path is not None else None
    return dict(case=case,scalar_rows=count,maximum_scalar_decode_difference=maximum,coordinates=coordinates,
        native_checkpoint=checkpoint,independent_estimators=estimates,receipt_sha256=digest(folder/'complete.json'))


def scalar_interval(first,second=None):
    groups=[list(map(float,first))]+([list(map(float,second))] if second is not None else [])
    if any(len(a)!=16 for a in groups): raise ValueError('Sixteen parents required')
    center=sum(statistics.fmean(a) for a in groups)
    variance=sum(statistics.variance(a)/16 for a in groups)
    half=2.131449545559323*math.sqrt(variance)
    return dict(mean=center,lower=center-half,upper=center+half)


def check_interval(record,expected):
    error=max(abs(record[key]-value) for key,value in expected.items())
    if error>1e-9: raise ValueError('Independent parent interval differs')
    return error


def check_decision(record):
    value=record['estimate']; lo=value['lower']; hi=value['upper']; margin=record['margin_GPa']
    expected=('within_margin' if lo>=-margin and hi<=margin else
        'resolved_difference' if lo>margin or hi < -margin else 'inconclusive')
    interaction=('resolved_nonzero' if lo>0 or hi<0 else
        'practically_small' if expected=='within_margin' else 'unresolved')
    if record['comparison']!=expected or record['interaction']!=interaction:
        raise ValueError('Full-precision interval decision differs')
    if record['meets_precision_goal']!=(value['halfwidth']<=.15):
        raise ValueError('Precision decision differs')


def verify_main_statistics(report,records):
    """Check every path and diagnostic from independent scalar parent sums."""
    errors=[]
    groups={}; signs={}
    for row in records.values():
        c=row['case']; key=(c['model'],c['sampler'],c['particles'],c['state'])
        if c['gamma']==0: groups.setdefault(key,{})[c['replica']]=row
        else: signs.setdefault(key,{}).setdefault(c['replica'],{})[1 if c['gamma']>0 else -1]=row
    def rows(key):
        if sorted(groups[key])!=list(range(16)): raise ValueError('Parent identities differ')
        return [groups[key][r] for r in range(16)]
    def components(row,window='primary',cadence='0.05'):
        w=row['windows'][window][cadence]
        return [w['nonlinear_density_GPa'],w['remaining_regular_GPa'],w['analytic']['boundary_GPa'],w['fluctuation_GPa']]
    def matrix(key,window='primary',quantity='microscopic'):
        result=[]
        for state in 'ABCD':
            if quantity=='microscopic': result.append([components(r,window) for r in rows((*key,state))]); continue
            pairs=signs[(*key,state)]
            if sorted(pairs)!=list(range(16)) or any(set(v)!={-1,1} for v in pairs.values()):
                raise ValueError('Both strain signs required for every parent')
            values=[]
            for r in range(16):
                plus=pairs[r][1]['scalar'][window]['means']; minus=pairs[r][-1]['scalar'][window]['means']
                strain=json.loads(main.PROTOCOL.read_text())['strain']
                cauchy=-(plus['pxy']-minus['pxy'])/(2*strain)
                values.append([cauchy if quantity=='finite_strain' else cauchy+(plus['pyy']+minus['pyy'])/2])
            result.append(values)
        return result
    def subtract(a,b):
        return [[[x-y for x,y in zip(ra,rb,strict=True)] for ra,rb in zip(sa,sb,strict=True)]
            for sa,sb in zip(a,b,strict=True)]
    def totals(a): return [[[math.fsum(r)] for r in s] for s in a]
    def check_path(path,a):
        labels=path['component_order']
        for s,state in enumerate('ABCD'):
            for j,label in enumerate(labels):
                errors.append(check_interval(path['states'][state][label],scalar_interval(r[j] for r in a[s])))
        for name,weights in WEIGHTS.items():
            outcome=path['contrasts'][name]
            for j,label in enumerate((*labels,'total')):
                values=[[r[j] if j<len(labels) else math.fsum(r) for r in state] for state in a]
                cold=[weights[0]*x+weights[1]*y for x,y in zip(values[0],values[1],strict=True)]
                warm=[weights[2]*x+weights[3]*y for x,y in zip(values[2],values[3],strict=True)]
                item=outcome['total'] if label=='total' else outcome['components'][label]
                errors.append(check_interval(item['estimate'],scalar_interval(cold,warm))); check_decision(item)
    for path in report['paths']:
        key=(path['model'],path['sampler'],path['particles']); window=path['window']; a=matrix(key,window)
        check_path(path['microscopic'],a)
        if 'finite_strain' in path:
            f=matrix(key,window,'finite_strain')
            check_path(path['finite_strain'],f); check_path(path['second_piola'],matrix(key,window,'second_piola'))
            check_path(path['microscopic_minus_finite_strain'],subtract(totals(a),f))
    for contrast in report['contrasts']:
        model=contrast['model']
        if contrast['kind']=='size':
            a=(model,'langevin',2048); b=(model,'langevin',864)
        elif contrast['kind']=='sampler':
            a=(model,'nose_hoover',contrast['particles']); b=(model,'langevin',contrast['particles'])
        else: raise ValueError('Unexpected contrast kind')
        check_path(contrast['microscopic'],subtract(matrix(a),matrix(b)))
        if 'finite_strain' in contrast:
            check_path(contrast['finite_strain'],subtract(matrix(a,quantity='finite_strain'),matrix(b,quantity='finite_strain')))
    for diagnostic in report['diagnostics']:
        d=diagnostic; state=d['state']; model=d['model']; sampler=d['sampler']; kind=d['kind']
        if kind in ('size','size_finite_strain'):
            quantity='finite_strain' if kind=='size_finite_strain' else 'microscopic'
            large=matrix((model,sampler,2048),quantity=quantity)['ABCD'.index(state)]
            small=matrix((model,sampler,864),quantity=quantity)['ABCD'.index(state)]
            values=[math.fsum(a)-math.fsum(b) for a,b in zip(large,small,strict=True)]
        else:
            selected=rows((model,sampler,d['particles'],state))
            if kind=='half_window': values=[math.fsum(components(r,'late'))-math.fsum(components(r,'early')) for r in selected]
            elif kind=='virial_cadence':
                values=[math.fsum(components(r,cadence=str(d['cadence_ps'])))-math.fsum(components(r)) for r in selected]
            elif kind=='curvature_route':
                values=[r['windows']['primary']['0.05'][d['route']]['total_GPa']-math.fsum(components(r)) for r in selected]
            else: raise ValueError('Unexpected diagnostic kind')
        errors.append(check_interval(d['result']['estimate'],scalar_interval(values))); check_decision(d['result'])
    return errors


def verify_statistics(analysis,kind):
    report=json.loads((analysis/'analysis.json').read_text()); records={}
    for name,entry in report['cases'].items():
        path=analysis/entry['path']
        if digest(path)!=entry['sha256']: raise ValueError('Case analysis bytes changed')
        records[name]=json.loads(gzip.decompress(path.read_bytes()))
    errors=[]
    if kind=='native':
        groups={e:sorted([r for r in records.values() if r['case']['engine']==e],key=lambda r:r['case']['replica']) for e in ('native','lammps')}
        def total(r,window):
            w=r['windows'][window]['0.05']
            return w['nonlinear_density_GPa']+w['remaining_regular_GPa']+w['analytic']['boundary_GPa']+w['fluctuation_GPa']
        for engine,rows in groups.items():
            if [r['case']['replica'] for r in rows]!=list(range(16)): raise ValueError('Companion parent identities differ')
            errors.append(check_interval(report['engines'][engine]['response'],scalar_interval(total(r,'primary') for r in rows)))
            for label,key in (('D','nonlinear_density_GPa'),('R','remaining_regular_GPa'),
                    ('boundary',None),('fluctuation','fluctuation_GPa')):
                def value(r):
                    w=r['windows']['primary']['0.05']
                    return w[key] if key else w['analytic']['boundary_GPa']
                errors.append(check_interval(report['engines'][engine]['components'][label],scalar_interval(value(r) for r in rows)))
        for label,key in (('D','nonlinear_density_GPa'),('R','remaining_regular_GPa'),
                ('boundary',None),('fluctuation','fluctuation_GPa')):
            def value(r):
                w=r['windows']['primary']['0.05']
                return w[key] if key else w['analytic']['boundary_GPa']
            values=[value(a)-value(b) for a,b in zip(groups['native'],groups['lammps'],strict=True)]
            errors.append(check_interval(report['paired_components']['values'][label],scalar_interval(values)))
        for d in report['diagnostics']:
            if d['kind']=='late_minus_early':
                values=[total(r,'late')-total(r,'early') for r in groups[d['engine']]]
            elif d['kind']=='native_minus_source':
                values=[total(a,'primary')-total(b,'primary') for a,b in zip(groups['native'],groups['lammps'],strict=True)]
            elif d['kind']=='curvature_route':
                values=[r['windows']['primary']['0.05'][d['route']]['total_GPa']-total(r,'primary') for r in groups[d['engine']]]
            elif d['kind']=='cadence':
                values=[r['windows']['primary'][str(d['cadence_ps'])]['analytic']['total_GPa']-total(r,'primary') for r in groups[d['engine']]]
            else: raise ValueError('Unexpected companion diagnostic')
            errors.append(check_interval(d['result']['estimate'],scalar_interval(values)))
            check_decision(d['result'])
    else: errors.extend(verify_main_statistics(report,records))
    return dict(intervals_checked=len(errors),maximum_interval_difference=max(errors,default=0.),
        method='Independent Python scalar means/variances and cold/warm sums; not the production matrix-transform implementation.')


def verify(data,out,kind,workers,parents_only=False,analysis=None):
    if kind=='main':
        p=json.loads(main.PROTOCOL.read_text()); settings=p; cases=main.parents(p)+( [] if parents_only else main.branches(p))
        folders=[data/'raw'/c['name'] for c in cases]
        windows=json.loads(main.ANALYSIS.read_text())['windows_ps']
    else:
        if parents_only: raise ValueError('Companion has no new NPT parents')
        p=json.loads(companion.PROTOCOL.read_text()); settings=companion.settings(p); cases=companion.cases(p)
        folders=[data/'raw'/c['engine']/c['name'] for c in cases]
        windows=p['windows_ps']
    report=json.loads((analysis/'analysis.json').read_text()) if analysis is not None else None
    if report is not None:
        expected={c['name'] if kind=='main' else c['engine']+'/'+c['name'] for c in cases if c['ensemble']=='NVT'}
        if set(report['cases'])!=expected: raise ValueError('Complete exact registered analysis cohort required')
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[]
        for folder,case in zip(folders,cases,strict=True):
            entry=report['cases'].get(case['name'] if kind=='main' else case['engine']+'/'+case['name']) if report else None
            path=analysis/entry['path'] if entry else None
            futures.append(pool.submit(verify_case,str(folder),case,settings,case.get('engine')!='native',str(path) if path else None,windows))
        for future in as_completed(futures): records.append(future.result())
    result=dict(passed=True,scope='NPT parent preflight only' if parents_only else 'Complete registered '+kind+' raw-record verification',
        cases=len(records),scalar_rows=sum(r['scalar_rows'] for r in records),
        coordinate_frames=sum((r['coordinates'] or {}).get('frames',0) for r in records),
        maximum_scalar_decode_difference=max(max(r['maximum_scalar_decode_difference'].values()) for r in records),
        records=records,program_sha256=digest(__file__),
        inputs=dict(environment_sha256=digest(data/'environment.json'),
            analysis_sha256=digest(analysis/'analysis.json') if analysis is not None else None))
    if analysis is not None: result['independent_statistics']=verify_statistics(analysis,kind)
    write_json(out,result); print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('kind',choices=('main','native'))
    parser.add_argument('--data',type=Path,required=True); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--analysis',type=Path); parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--parents-only',action='store_true'); a=parser.parse_args()
    verify(a.data.resolve(),a.out.resolve(),a.kind,a.workers,a.parents_only,a.analysis.resolve() if a.analysis else None)

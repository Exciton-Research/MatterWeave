"""Finished free-energy estimators versus source tools and exact partition sums."""

import argparse
import hashlib
import json
from math import exp,log
from pathlib import Path
from random import Random
import subprocess
import sys

from matterweave import bennett_free_energy,thermodynamic_integration,finite_difference_integration,free_energy_path


def run_tool(args,root,script,arguments,stdin=None):
    source=args.lammps_root/'tools/fep'/script;result=subprocess.run([sys.executable,str(source),*map(str,arguments)],input=stdin,text=True,capture_output=True,timeout=45);(root/(script+'.stdout')).write_text(result.stdout);(root/(script+'.stderr')).write_text(result.stderr)
    if result.returncode:raise AssertionError((script,result.returncode,result.stdout,result.stderr))
    return result.stdout


def benchmark(args):
    rng=Random(172);records=[];gas=.008314/4.184
    for i in range(48):
        root=args.out/('bar-'+str(i));root.mkdir();temperature=(100.,300.,600.)[i%3];kt=gas*temperature;first=tuple(rng.uniform(-2.,2.)*kt for _ in range(8));second=tuple(rng.uniform(-2.,2.)*kt for _ in range(8));paths=[]
        for name,values in (('forward',first),('reverse',second)):
            path=root/(name+'.dat');path.write_text(''.join(f'{j} {value:.17g}\n' for j,value in enumerate(values)));paths.append(path)
        output=run_tool(args,root,'bar.py',(temperature,*paths,-10*kt,10*kt));source=float(output.split('deltaA = ')[1].split()[0]);native=bennett_free_energy(first,second,temperature,boltzmann=gas);error=abs(native-source)
        if error>1.1e-4:raise AssertionError(('source BAR',i,error))
        records.append(dict(case=root.name,source=source,native=native,error=error,temperature=temperature,equal_counts=True))
    for i,(a,b,h,volume) in enumerate((a,b,h,volume) for a,b in ((.2,.3),(1.,2.),(-.5,.7)) for h in (.001,-.001) for volume in (False,True)):
        root=args.out/('integration-'+str(i));root.mkdir();temperature=300.;kt=gas*temperature;grid=tuple(j/20 for j in range(21));work=tuple((a*(x+h)**2+b*(x+h))-(a*x*x+b*x) for x in grid);lines=[]
        for j,value in enumerate(work):
            v=1.+j/20 if volume else 1.;factor=exp(-value/kt)*v;lines.append(f'{j} {value:.17g} {factor:.17g}'+(f' {v:.17g}' if volume else '')+'\n')
        data=''.join(lines);(root/'data.dat').write_text(data);source_nti=float(run_tool(args,root,'nti.py',(temperature,h),data));source_fdti=float(run_tool(args,root,'fdti.py',(temperature,h),data));native_nti=thermodynamic_integration(grid,tuple(value/h for value in work));native_fdti=finite_difference_integration(grid,tuple((value,) for value in work),temperature,h,boltzmann=gas);error=max(abs(native_nti-source_nti),abs(native_fdti-source_fdti))
        if error>3e-11:raise AssertionError(('source integration',i,error))
        records.append(dict(case=root.name,source_nti=source_nti,native_nti=native_nti,source_fdti=source_fdti,native_fdti=native_fdti,error=error,expected_forward_difference=a+b+a*h))
    for i,(temperature,weighted) in enumerate((t,v) for t in (.7,2.) for v in (False,True)):
        root=args.out/('path-'+str(i));root.mkdir();stages=tuple(tuple(rng.uniform(-.2,.2) for _ in range(4)) for _ in range(12));weights=tuple(tuple(rng.uniform(.1,3.) if weighted else 1. for _ in range(4)) for _ in stages);lines=[]
        for j,(values,w) in enumerate(zip(stages,weights)):
            mean=sum(weight*exp(-value/temperature) for value,weight in zip(values,w))/len(w);volume=sum(w)/len(w);lines.append(f'{j} 0 {mean:.17g} {volume:.17g}\n')
        path=root/'data.dat';path.write_text(''.join(lines));source=float(run_tool(args,root,'fep.py',('lj',temperature,path)));native=free_energy_path(stages,temperature,weights=weights);error=abs(source-native)
        if error>2e-14:raise AssertionError(('source path',i,error))
        records.append(dict(case=root.name,source=source,native=native,error=error,temperature=temperature,volume_weighted=weighted))
    return records


def independent():
    rng=Random(173);records=[]
    for i in range(96):
        a=tuple(rng.randint(1,4) for _ in range(3));b=tuple(rng.randint(1,4) for _ in range(3));temperature=rng.uniform(.1,3.);work=tuple(temperature*log(x/y) for x,y in zip(a,b));first=tuple(value for value,count in zip(work,a) for _ in range(count));second=tuple(-value for value,count in zip(work,b) for _ in range(count));expected=-temperature*log(sum(b)/sum(a));actual=bennett_free_energy(first,second,temperature);error=abs(actual-expected)
        if error>3e-12*temperature:raise AssertionError(('analytic partition BAR',i,error))
        records.append(dict(reference_counts=a,perturbed_counts=b,temperature=temperature,expected=expected,actual=actual,error=error))
    return records


def audit(args):
    root=args.out/'exact-root-audit';root.mkdir();paths=[]
    for name in ('forward','reverse'):
        path=root/(name+'.dat');path.write_text('0 0\n1 0\n');paths.append(path)
    output=run_tool(args,root,'bar.py',(300,*paths));source=float(output.split('deltaA = ')[1].split()[0]);native=bennett_free_energy((0.,0.),(0.,0.),300,boltzmann=.008314/4.184);assert native==0. and abs(source)>1.;return dict(case=root.name,source=source,native=native,reason='source bisection does not return an exact midpoint root')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lammps-root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lammps_root=args.lammps_root.resolve();args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True);source=benchmark(args);result=dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_tools={name:hashlib.sha256((args.lammps_root/'tools/fep'/name).read_bytes()).hexdigest() for name in ('bar.py','nti.py','fdti.py','fep.py')},source=source,independent=independent(),source_audits=[audit(args)]);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),independent_controls=len(result['independent']),source_audits=1)),flush=True)


if __name__=='__main__':main()

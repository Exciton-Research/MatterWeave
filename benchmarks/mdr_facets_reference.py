"""Build an isolated source-history audit binary without editing the source tree."""

import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True);parser.add_argument('--archive',type=Path,required=True);parser.add_argument('--main-object',type=Path,required=True);parser.add_argument('--lepton',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--cxx',default='c++');parser.add_argument('--ar',default='ar');args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);source=args.source.resolve();original=(source/'src/GRANULAR/fix_wall_gran_region.cpp').read_text();changed=original.replace('c2r[m] = inew;','c2r[inew] = m;').replace('c2r[iadd] = inew;','c2r[inew] = iadd;')
    if changed==original or original.count('c2r[m] = inew;')!=1 or original.count('c2r[iadd] = inew;')!=1:raise ValueError('audit expects the two pinned source-history assignments')
    path=args.out/'fix_wall_gran_region.cpp';path.write_text(changed);patch=''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),fromfile='src/GRANULAR/fix_wall_gran_region.cpp',tofile='src/GRANULAR/fix_wall_gran_region.cpp'));(args.out/'history-index.patch').write_text(patch);obj=args.out/'fix_wall_gran_region.cpp.o';archive=args.out/'liblammps.a';shutil.copyfile(args.archive,archive);commands=[[args.cxx,'-O3','-DNDEBUG','-std=c++17','-fPIC','-DLAMMPS_SMALLBIG','-DLAMMPS_MEMALIGN=64','-I'+str(source/'src'),'-I'+str(source/'third_party'),'-I'+str(source/'src/STUBS'),'-I'+str(source/'src/GRANULAR'),'-c',str(path),'-o',str(obj)],[args.ar,'r',str(archive),str(obj)],[args.cxx,'-O3',str(args.main_object),str(archive),str(args.lepton),'-lm','-ldl','-o',str(args.out/'lmp')],[args.cxx,'-O3',str(args.main_object),str(args.archive),str(args.lepton),'-lm','-ldl','-o',str(args.out/'lmp-baseline')]]
    for command in commands:subprocess.run(command,check=True)
    normal_original=(source/'src/GRANULAR/gran_sub_mod_normal.cpp').read_text();normal_changed=normal_original.replace('MDR_EPSILON1 = 1e-10','MDR_EPSILON1 = 1e-14')
    if normal_changed==normal_original:raise ValueError('audit expects the pinned adhesive Newton tolerance')
    normal_path=args.out/'gran_sub_mod_normal.cpp';normal_path.write_text(normal_changed);(args.out/'adhesive-tolerance.patch').write_text(''.join(difflib.unified_diff(normal_original.splitlines(True),normal_changed.splitlines(True),fromfile='src/GRANULAR/gran_sub_mod_normal.cpp',tofile='src/GRANULAR/gran_sub_mod_normal.cpp')));normal_obj=args.out/'gran_sub_mod_normal.cpp.o';tight_archive=args.out/'liblammps-tight.a';shutil.copyfile(archive,tight_archive);compile_normal=list(commands[0]);compile_normal[compile_normal.index(str(path))]=str(normal_path);compile_normal[compile_normal.index(str(obj))]=str(normal_obj);tight_commands=[compile_normal,[args.ar,'r',str(tight_archive),str(normal_obj)],[args.cxx,'-O3',str(args.main_object),str(tight_archive),str(args.lepton),'-lm','-ldl','-o',str(args.out/'lmp-tight')]]
    for command in tight_commands:subprocess.run(command,check=True)
    commands.extend(tight_commands)
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();(args.out/'audit-build.json').write_text(json.dumps(dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',original_source_sha256=hashlib.sha256(original.encode()).hexdigest(),patched_source_sha256=digest(path),original_archive_sha256=digest(args.archive),patched_binary_sha256=digest(args.out/'lmp'),baseline_binary_sha256=digest(args.out/'lmp-baseline'),tight_binary_sha256=digest(args.out/'lmp-tight'),commands=commands),indent=2)+'\n');print('Built separate baseline and history-index audit binaries')


if __name__=='__main__':main()

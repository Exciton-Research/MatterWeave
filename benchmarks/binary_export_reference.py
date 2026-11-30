#!/usr/bin/env python3
"""Build the unchanged source binary2txt reader outside the source tree."""

import argparse
from pathlib import Path
import subprocess


def build(source_root,out,cmake='cmake'):
    source_root=Path(source_root).resolve();out=Path(out).resolve();directory=out/'source';directory.mkdir(parents=True,exist_ok=True);source=source_root/'tools/binary2txt.cpp'
    if not source.is_file():raise ValueError('binary export reference needs the source tools/binary2txt.cpp')
    # A bracket argument keeps the local source path literal in CMake.
    if ']==]' in str(source):raise ValueError('unsupported CMake source path')
    (directory/'CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.16)\nproject(binary_export_reader LANGUAGES CXX)\nadd_executable(binary2txt [==['+str(source)+']==])\nset_property(TARGET binary2txt PROPERTY CXX_STANDARD 17)\n');commands=[[str(cmake),'-S',str(directory),'-B',str(out/'build'),'-DCMAKE_BUILD_TYPE=Release'],[str(cmake),'--build',str(out/'build'),'-j','2']]
    for index,command in enumerate(commands):
        completed=subprocess.run(command,capture_output=True,text=True,timeout=120);(out/('configure.log' if not index else 'build.log')).write_text(completed.stdout+completed.stderr)
        if completed.returncode:raise RuntimeError('source binary2txt build failed; see '+str(out))
    return out/'build/binary2txt'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--cmake',default='cmake');args=parser.parse_args();print(build(args.source_root,args.out,args.cmake))


if __name__=='__main__':main()

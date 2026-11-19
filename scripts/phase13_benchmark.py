"""Paired Linux CLI time and compiler RSS; call with Phase 12 and Phase 13 release executables."""
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

root=Path(__file__).resolve().parents[1]
base,candidate=(Path(p).resolve() for p in sys.argv[1:])
if hasattr(os,'sched_setaffinity'):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})

def run(exe,*args):
    return subprocess.run([exe,*args],capture_output=True,check=True).stdout

with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    rss=folder/'rss'
    subprocess.run(['cc','-O2',root/'benchmarks/peak_rss.c','-o',rss],check=True)
    project=folder/'project'
    shutil.copytree(root/'examples/phase13/english',project)
    case=folder/'timed.mn'
    pair=[('parent',base),('phase13',candidate)]
    workloads=[
        ('legacy_dispatch','fn f(x:i64)->i64{return x+1;}fn main(){'+'f(41);'*128+'}',pair),
        ('legacy_tensor',(root/'benchmarks/data/matmul.mn').read_text(),pair),
        ('monomorphic','fn id(x:i64)->i64{return x;}fn main(){print(id(7));}',pair),
        ('generic','fn id<T>(x:T)->T{return x;}fn main(){print(id(7));}',pair[1:]),
        ('collection','import std::collections as c;fn main(){print(c::sum(c::range(1024)));}',pair[1:]),
        ('string','import std::string as s;fn main(){print(s::chars("'+'Монгол'*512+'"));}',pair[1:]),
        ('project',None,pair[1:])]
    results={'binary_bytes':{k:e.stat().st_size for k,e in pair},'samples':{}}
    for name,source,builds in workloads:
        entry=project if source is None else case
        if source is not None:case.write_text(source)
        for cmd in ['check','compile','exec','run']:
            for i in range(34):
                for label,exe in (builds if i%2==0 else builds[::-1]):
                    wire=(project/'src/main.mnbc' if source is None else case.with_suffix('.mnbc'))
                    saved=folder/(name+label+'.mnbc')
                    args=[cmd, saved if cmd=='exec' else entry]
                    if cmd=='compile' and wire.exists():
                        raise RuntimeError(f'Output already exists: {wire}')
                    start=perf_counter_ns();run(exe,*args);elapsed=perf_counter_ns()-start
                    key=f'{name}/{cmd}/{label}'
                    arr=results['samples'].setdefault(key,[])
                    if i>=4:arr.append(elapsed)
                    if cmd=='compile':
                        wire.replace(saved)
                        results.setdefault('bytecode_bytes',{})[name+'/'+label]=saved.stat().st_size
        for label,exe in builds:
            results.setdefault('compiler_maxrss_KiB',{})[name+'/'+label]=[int(run(rss,exe,'check',entry)) for _ in range(9)]
    results['medians_ns']={k:int(statistics.median(v)) for k,v in results['samples'].items()}
    print(json.dumps(results,indent=2))

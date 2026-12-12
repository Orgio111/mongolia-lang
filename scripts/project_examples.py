"""Verify project examples as projects; keep every source under examples accounted for."""
import json
import subprocess
from pathlib import Path


def verify_projects(root, binary, runner=()):
    sources = set()
    for spec in json.loads((root/'verification/projects.json').read_text(encoding='utf-8')):
        project = Path(spec['root'])
        sources.update((project / p).as_posix() for p in spec['sources'])
        for args, expected in ((['check',project],''), (['run',project],spec['run']),
                               (['run',project,'--backend','vm'],spec['run']), (['test',project],spec['test'])):
            result=subprocess.run([*runner,binary,*args],cwd=root,capture_output=True,text=True,encoding='utf-8',timeout=20,check=False)
            if (result.returncode,result.stdout,result.stderr)!=(0,expected,''):
                raise SystemExit(f'{args}: {result}')
    return sources

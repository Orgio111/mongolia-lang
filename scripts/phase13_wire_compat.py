"""Round-trip real Phase 12 files and exercise both directions of the format boundary."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
root=Path(__file__).resolve().parents[1]
old,new=map(lambda p:Path(p).resolve(),sys.argv[1:])
def observe(binary,*args):
    p=subprocess.run([binary,*args],capture_output=True,timeout=15)
    return p.returncode,p.stdout,p.stderr
with tempfile.TemporaryDirectory() as temp:
    source=Path(temp)/'example.mn'
    wire=source.with_suffix('.mnbc')
    compared=0
    for c in json.loads((root/'verification/examples.json').read_text()):
        if c['exit_code'] or c['file'].startswith(('examples/phase13/', 'examples/phase14/', 'examples/phase15/')):continue
        source.write_bytes((root/c['file']).read_bytes())
        for flags in ([],['--no-opt']):
            images=[]
            for compiler in (old,new):
                assert observe(compiler,'compile',source,*flags)==(0,b'',b'')
                for runner in (old,new):
                    assert observe(runner,'verify',wire)==(0,b'',b'')
                    assert observe(runner,'exec',wire)==(0,c['stdout'].encode(),b'')
                    compared+=1
                images.append(wire.read_bytes());wire.unlink()
            assert images[0]==images[1]
    source.write_text('fn main(){print([1,2]);}')
    assert observe(new,'compile',source)==(0,b'',b'')
    assert observe(new,'verify',wire)==(0,b'',b'')
    assert observe(old,'verify',wire)[0]==1
print(f'{compared} cross-version executions passed. All legacy images byte-identical. Parent rejected MNBC 2.')

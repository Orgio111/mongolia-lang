"""Compare source execution in both modes, then run a file using a fresh process."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
binary = Path(sys.argv[1]).resolve()
sources = [(root/c["file"]).read_bytes() for c in json.loads((root/"verification/examples.json").read_text())]
sources += [s.encode() for s in (
    "fn main(){print(99);print(1/0);}", "fn main(){main();}", "fn main(){print(9223372036854775807+1);}",
    "fn f(x:i64)->i64{return f(x*2);}fn main(){print(f(1));}", "fn main(){print(i64(0.0/0.0));}",
    "fn main(){print(-0.0);print(1.0/0.0);}", "функц main(){let café=12;хэвлэх(cafe\u0301);}",
    "fn main(){print(missing);}", "fn main(){print(true+2);}", "функц main(){хэвлэх(1/0);}",
)]
sources.append(b"fn main(){\xff}")
def observe(*args):
    p = subprocess.run([binary,*args], capture_output=True, timeout=10)
    return p.returncode,p.stdout,p.stderr

pairs = images = 0
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/"case.mn"
    wire=path.with_suffix(".mnbc")
    for src in sources:
        path.write_bytes(src)
        for lang in ("en","mn"):
            expected=observe("run",path,"--backend","interpreter","--lang",lang)
            for flags in ([],["--no-opt"]):
                vm=observe("run",path,"--backend","vm","--lang",lang,*flags)
                if vm!=expected:raise ValueError((src,lang,flags,expected,vm))
                pairs+=1
                build=observe("compile",path,"--lang",lang,*flags)
                if build[0]==0:
                    if observe("verify",wire)!=(0,b"",b""):raise ValueError("artifact failed verification")
                    result=observe("exec",wire,"--lang",lang)
                    if result[:2]!=expected[:2] or (result[0] and expected[2].split(b"[")[1].split(b"]")[0] not in result[2]):
                        raise ValueError((src,result,expected))
                    wire.unlink()
                    images+=1
                elif build!=expected:raise ValueError((src,build,expected))
print(json.dumps(dict(inputs=len(sources),source_mode_pairs=pairs,compiled_images=images)))

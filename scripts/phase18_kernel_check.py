"""Check each strict bridge level against a scalar O0 oracle under ASan and UBSan."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    cc = os.environ.get("CC", "cc")
    flags = ["-std=c11","-Wall","-Wextra","-Werror","-fno-fast-math","-ffp-contract=off",
             "-fsanitize=address,undefined","-fno-sanitize-recover=all","-fno-omit-frame-pointer"]
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        oracle = dest/"oracle.o"
        subprocess.run([cc,*flags,"-O0","-c",ROOT/"benchmarks/phase18_kernel.c","-o",oracle],check=True)
        for level in range(4):
            for dispatch_flags in ([], ["-DMN_BASELINE_ONLY"]):
                exe = dest/f"check{level}"
                subprocess.run([cc,*flags,f"-O{level}",*dispatch_flags,ROOT/"crates/mn-cli/src/native/bridge.c",oracle,"-o",exe],check=True)
                subprocess.run([exe,"verify"],check=True)
                print(f"O{level} {dispatch_flags or ['runtime dispatch']} passed",flush=True)


if __name__ == "__main__":
    main()

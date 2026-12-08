"""Phase 13 local project and backend comparisons. Usage: python3 FILE /path/to/mn"""
import argparse
from pathlib import Path
import subprocess
import tempfile


def run(binary, *args):
    p = subprocess.run([binary, *args], capture_output=True, timeout=15, check=False)
    return p.returncode, p.stdout, p.stderr


def check(binary, directory, source, output=None, error=None):
    path = directory / 'main.mn'
    path.write_text(source, encoding='utf-8')
    artifact = path.with_suffix('.mnbc')
    if artifact.exists():
        artifact.unlink()
    for lang in ('en', 'mn'):
        reference = run(binary, 'run', path, '--backend', 'interpreter', '--lang', lang)
        for flags in ([], ['--no-opt']):
            actual = run(binary, 'run', path, '--backend', 'vm', '--lang', lang, *flags)
            if actual != reference:
                raise AssertionError((source, lang, flags, reference, actual))
        if error is not None:
            if reference[0] != 1 or reference[1] or error.encode() not in reference[2]:
                raise AssertionError((source, reference, error))
            if run(binary, 'compile', path, '--lang', lang)[0] != 1 or artifact.exists():
                raise AssertionError('invalid source produced an artifact')
        elif reference != (0, output.encode('utf-8'), b''):
            raise AssertionError((source, reference, output))
    if error is None:
        for flags in ([], ['--no-opt']):
            if run(binary, 'compile', path, *flags) != (0, b'', b''):
                raise AssertionError('compile failed')
            if run(binary, 'verify', artifact) != (0, b'', b''):
                raise AssertionError('verify failed')
            if run(binary, 'exec', artifact) != (0, output.encode(), b''):
                raise AssertionError('artifact output mismatch')
            artifact.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    binary = parser.parse_args().binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/'lib.mn').write_text('module lib; trait Twice { fn twice(x:Self)->Self; }\n'
                                   'impl Twice for i64 { fn twice(x:i64)->i64{return x+x;} }\n'
                                   'fn apply<T:Twice>(x:T)->T{return Twice::twice(x);}\n'
                                   'pub fn total(x:i64)->i64{return apply<i64>(x);}', encoding='utf-8')
        check(binary, root, 'импорт lib гэж сан; функц main(){хэвлэх(сан::total(21));}', '42\n')
        check(binary, root, 'import lib; fn main(){print(lib::apply(21));}', error='E_PRIVATE')
        check(binary, root, 'import std::collections as c; import std::error as e; '
              'fn main(){let v:Vec<i64>=c::push(c::vector([2,4,6]),8);'
              'print(e::unwrap_or(c::get(v,3),-1));print(e::unwrap_or(c::get(v,-1),-1));}', '8\n-1\n')
        check(binary, root, 'import std::tensor as t; import std::string as s; '
              'fn main(){print(t::transpose([[1.0,2.0]]));print(s::chars("Монгол"));}',
              '[[1.0], [2.0]]\n6\n')
        (root/'a.mn').write_text('import b; pub fn x(){}', encoding='utf-8')
        (root/'b.mn').write_text('import a; pub fn y(){}', encoding='utf-8')
        check(binary, root, 'import a; fn main(){}', error='E_MODULE_CYCLE')
    print('Five project fixtures passed in both diagnostic languages.')


if __name__ == '__main__':
    main()

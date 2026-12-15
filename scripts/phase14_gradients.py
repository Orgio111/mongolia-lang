"""Validate Phase 14 AD against independent numerical and analytic oracles."""

import argparse
import ast
import math
from pathlib import Path
import random
import subprocess
import tempfile


SEED = 14003
REPO = Path(__file__).resolve().parents[1]


def command(binary, *args, success=True):
    run = subprocess.run([binary, *args], capture_output=True, text=True,
                         encoding="utf-8", timeout=20, check=False)
    if success and (run.returncode != 0 or run.stderr):
        raise AssertionError((args, run.returncode, run.stdout, run.stderr))
    return run


def execute(binary, directory, name, source):
    path = directory / f"{name}.mn"
    path.write_text(source, encoding="utf-8")
    command(binary, "check", path)
    reference = command(binary, "run", path, "--backend", "interpreter").stdout
    for flags in ([], ["--no-opt"]):
        live = command(binary, "run", path, "--backend", "vm", *flags).stdout
        if live != reference:
            raise AssertionError((name, flags, "live VM", live, reference))
        command(binary, "compile", path, *flags)
        image = path.with_suffix(".mnbc")
        command(binary, "verify", image)
        standalone = command(binary, "exec", image).stdout
        if standalone != reference:
            raise AssertionError((name, flags, "bytecode", standalone, reference))
        image.unlink()
    return reference.splitlines()


def reject(binary, directory, name, source, codes, imported=None):
    path = directory / f"fail_{name}.mn"
    path.write_text(source, encoding="utf-8")
    catalog = {}
    for lang in ("en", "mn"):
        previous = None
        for args in (("check", path), ("run", path, "--backend", "interpreter"),
                     ("run", path, "--backend", "vm"), ("compile", path)):
            result = command(binary, *args, "--lang", lang, success=False)
            if (result.returncode != 1 or result.stdout or "^" not in result.stderr
                    or not any(code in result.stderr for code in codes)):
                raise AssertionError((name, lang, args, codes, result))
            if previous is not None and result.stderr != previous:
                raise AssertionError((name, lang, "inconsistent diagnostics", args))
            if imported is not None and imported not in result.stderr:
                raise AssertionError((name, lang, "missing imported source", result.stderr))
            previous = result.stderr
        catalog[lang] = previous
    if catalog["en"] == catalog["mn"] or path.with_suffix(".mnbc").exists():
        raise AssertionError((name, "localized diagnostic or image leakage", catalog))


def compare(label, actual, expected, tolerance=2e-12):
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError((label, "wrong shape", actual, expected))
        for index, (got, want) in enumerate(zip(actual, expected)):
            compare(f"{label}[{index}]", got, want, tolerance)
    elif not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError((label, actual, expected))


def finite_difference(f, x):
    h = 1e-5 * max(1.0, abs(x))
    return (f(x + h) - f(x - h)) / (2.0 * h)


def scalars(binary, directory, rng):
    # f(x) = -(x^3 - x) / (x+3). Reuse the product in the inlined helper.
    source = """
fn product(x:f64,y:f64)->f64 { return x*y; }
fn loss(x:f64)->f64 { let xx=product(x,x); return -(xx*x-x)/(x+3.0); }
fn main(){
"""
    samples = []
    for _ in range(24):
        x, tangent, seed = (rng.uniform(-1.8, 1.8) for _ in range(3))
        samples.append((x, tangent, seed))
        source += f"print(loss({x:.17f}));print(grad(loss)({x:.17f}));"
        source += f"print(jvp(loss)({x:.17f},{tangent:.17f}));"
        source += f"print(vjp(loss)({x:.17f},{seed:.17f}));\n"
    lines = execute(binary, directory, "scalars", source + "}")
    if len(lines) != len(samples) * 4:
        raise AssertionError(("scalars", len(lines)))
    worst = 0.0
    for i, (x, tangent, seed) in enumerate(samples):
        def primal(point):
            return (point - point ** 3) / (point + 3)

        deriv = ((1 - 3 * x * x) * (x + 3) - (x - x ** 3)) / (x + 3) ** 2
        f, g, j, v = map(float, lines[i * 4:i * 4 + 4])
        compare(f"scalar {i}", [f, g, j, v],
                [primal(x), deriv, deriv * tangent, deriv * seed])
        difference = finite_difference(primal, x)
        compare(f"coordinate difference {i}", g, difference, 2e-7)
        compare(f"scalar duality {i}", seed * j, v * tangent)
        worst = max(worst, abs(g - difference))
    return worst


def transpose(values):
    return list(map(list, zip(*values)))


def matmul(x, y):
    return [[sum(a * b for a, b in zip(row, col)) for col in transpose(y)]
            for row in x]


def inner(x, y):
    return sum(a * b for rx, ry in zip(x, y) for a, b in zip(rx, ry))


def tensors(binary, directory, rng):
    source = """
import std::tensor as t;
fn project(x:Tensor<f64,[2,3]>)->Tensor<f64,[2,2]> {
    let weights=[[2.0,1.0],[0.5,-3.0],[-2.0,4.0]];
    return t::transpose(x@weights);
}
fn loss(x:Tensor<f64,[2,3]>)->f64 {
    let y=project(x);
    return t::sum(y*y);
}
fn right(x:Tensor<f64,[2,3]>)->Tensor<f64,[1,3]> {
    return [[2.0,-1.0]] @ x;
}
fn elementwise(x:Tensor<f64,[2,3]>)->f64 {
    let k=[[2.0,3.0,4.0],[5.0,6.0,7.0]];
    return t::sum((k-x)/(x+k));
}
fn main(){
"""
    def matrix(r, c):
        return [[rng.randrange(-8, 9) / 8 for _ in range(c)] for _ in range(r)]
    x, tangent, seed = matrix(2, 3), matrix(2, 3), matrix(2, 2)
    source += f"let x={x};let direction={tangent};let seed={seed};\n"
    source += """print(loss(x));print(grad(loss)(x));
    print(jvp(project)(x,direction));print(vjp(project)(x,seed));
    print(jvp(right)(x,direction));print(vjp(right)(x,[[0.5,-0.5,2.0]]));
    print(grad(elementwise)(x));}"""
    vals = list(map(ast.literal_eval, execute(binary, directory, "tensors", source)))
    f, g, tangent_y, cotangent_x, right_tangent, right_cotangent, elem_g = vals
    w = [[2., 1.], [.5, -3.], [-2., 4.]]
    def loss(y):
        p = matmul(y, w)
        return inner(p, p)
    compare("loss", f, loss(x))
    compare("matmul loss grad", g,
            [[2 * z for z in row] for row in matmul(matmul(x, w), transpose(w))])
    worst = 0.0
    for i, row in enumerate(x):
        for j, cell in enumerate(row):
            def vary(scalar):
                coords = [r.copy() for r in x]
                coords[i][j] = scalar
                return loss(coords)
            d = finite_difference(vary, cell)
            compare(f"tensor difference {i},{j}", g[i][j], d, 2e-7)
            worst = max(worst, abs(g[i][j] - d))
    compare("tensor tangent", tangent_y, transpose(matmul(tangent, w)))
    compare("tensor cotangent", cotangent_x, matmul(transpose(seed), transpose(w)))
    compare("tensor duality", inner(tangent_y, seed), inner(tangent, cotangent_x))
    compare("right operand tangent", right_tangent, matmul([[2., -1.]], tangent))
    compare("right operand cotangent", right_cotangent,
            matmul([[2.], [-1.]], [[.5, -.5, 2.]]))
    k = [[2., 3., 4.], [5., 6., 7.]]
    compare("elementwise quotient", elem_g, [
        [-2 * c / (u + c) ** 2 for u, c in zip(a, b)] for a, b in zip(x, k)])
    return worst


def edges(binary, directory):
    # Tensor literal cells depend on a scalar input, with repeated and unrelated cells.
    source = """
import std::tensor as t;
fn cells(x:f64)->Tensor<f64,[2,2]> { return [[x,x*x],[2.0,-x]]; }
fn one(x:Tensor<f64,[1,1]>)->f64 { return t::sum(x); }
fn constant(x:Tensor<f64,[1,2]>)->f64 { return 4.0; }
fn main(){
    print(jvp(cells)(2.0,0.25));print(vjp(cells)(2.0,[[3.0,4.0],[5.0,6.0]]));
    print(grad(one)([[0.0]]));print(grad(constant)([[2.0,3.0]]));
}"""
    expected = [[[.25, 1.], [0., -.25]], 13., [[1.]], [[0., 0.]]]
    compare("edges", list(map(ast.literal_eval, execute(binary, directory, "edges", source))), expected)
    outputs = []
    for name in ("energy", "energy_mn"):
        text = (REPO / "examples" / "phase14" / (name + ".mn")).read_text(encoding="utf-8")
        outputs.append(execute(binary, directory, name, text))
    if outputs[0] != outputs[1]:
        raise AssertionError(("bilingual example", outputs))
    compare("examples", list(map(ast.literal_eval, outputs[0])),
            [25., [[6., 8.]], 20., [[3., 4.]]])
    (directory / "smooth.mn").write_text(
        "module smooth; pub fn square(x:f64)->f64{return x*x;}", encoding="utf-8")
    mixed = "импорт smooth гэж сан; функц main(){print(уламжлал(сан::square)(-5.0));}"
    compare("qualified target", float(execute(binary, directory, "mixed", mixed)[0]), -10.)


def invalid_programs(binary, directory):
    cases = [
        ("discrete", "fn f(x:i64)->i64{return x;}", "grad(f)(1)", ["E_AD"]),
        ("tensor_output", "fn f(x:f64)->Tensor<f64,[1,1]>{return [[x]];}",
         "grad(f)(2.0)", ["E_AD"]),
        ("recursion", "fn f(x:f64)->f64{return f(x);}", "grad(f)(1.0)", ["E_AD"]),
        ("nested", "fn inner(x:f64)->f64{return x*x;} fn f(x:f64)->f64{return grad(inner)(x);}",
         "grad(f)(1.0)", ["E_AD"]),
        ("bad_seed", "fn f(x:f64)->f64{return x;}", "vjp(f)(1.0,true)", ["E_TYPE", "E_AD"]),
        ("zero_axis", "fn f(x:Tensor<f64,[1,0]>)->f64{return 1.0;}",
         "grad(f)([[1.0]])", ["E_SHAPE", "E_TYPE", "E_SYNTAX"]),
    ]
    for name, definitions, expression, codes in cases:
        reject(binary, directory, name, definitions + "fn main(){print(" + expression + ");}", codes)
    # The offending operation lives in an imported helper, with an explicit file-relative span.
    (directory / "effect.mn").write_text(
        "module effect;\nfn log(x:f64)->f64{ print(x); return x; }\n"
        "pub fn value(x:f64)->f64{ return log(x); }", encoding="utf-8")
    reject(binary, directory, "effect", "import effect; fn main(){print(grad(effect::value)(2.0));}",
           ["E_AD"], imported="effect.mn")
    # f16/f32/f64 are reserved type keywords; g{i} avoids the collision.
    functions = ["fn g0(x:f64)->f64{return x*x;}"]
    for i in range(1, 19):
        functions.append(f"fn g{i}(x:f64)->f64{{return g{i-1}(x)+g{i-1}(x);}}")
    reject(binary, directory, "budget", "\n".join(functions) + "fn main(){print(grad(g18)(1.0));}",
           ["E_LIMIT"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve(strict=True)
    rng = random.Random(SEED)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        scalar_error = scalars(binary, directory, rng)
        tensor_error = tensors(binary, directory, rng)
        edges(binary, directory)
        invalid_programs(binary, directory)
    print(f"seed={SEED}; 24 scalar and 6 tensor coordinates checked")
    print(f"max absolute centered-difference error: scalar={scalar_error:.6g}, tensor={tensor_error:.6g}")
    print("Analytic, duality, bilingual, module, backend, image and rejection checks passed.")


if __name__ == "__main__":
    main()

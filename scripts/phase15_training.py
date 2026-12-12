"""Train and replay the checked two-layer CPU model against a scalar Python reference."""
import argparse
import csv
import math
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/data/phase15.csv"
SEED = 15003
RATE = 0.02
BATCH = 4


def invoke(binary, *args, reject=False):
    process = subprocess.run(
        [str(binary), *(str(arg) for arg in args)],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if reject:
        if process.returncode <= 0 or "panicked" in process.stderr or not process.stderr.strip():
            raise AssertionError(f"expected a diagnostic for {args}: {process}")
    elif process.returncode or process.stderr:
        raise AssertionError(f"{args}: {process.stderr!r}, exit {process.returncode}")
    return process.stdout.strip()


def reported_loss(line, step):
    match = re.fullmatch(r"step=(\d+) loss=([^\s]+)", line)
    if not match or int(match[1]) != step:
        raise AssertionError(f"expected completed step {step}; got {line!r}")
    return float(match[2])


def weights(binary, model):
    line = invoke(binary, "inspect", model)
    match = re.search(r"^weights=([^\n]+)$", line, re.MULTILINE)
    if not match:
        raise AssertionError(f"invalid parameter output: {line!r}")
    result = [float(s) for s in match[1].split(",")]
    if len(result) != 7 or not all(map(math.isfinite, result)):
        raise AssertionError(f"invalid weights {result}")
    return result


def objective(p, rows):
    w0, b0, w1, b1, v0, v1, bias = p
    gradient = [0.] * 7
    loss = 0.
    for x, y in rows:
        a, b = w0 * x + b0, w1 * x + b1
        residual = v0 * a**2 + v1 * b**2 + bias - y
        loss += residual**2
        jacobian = (2*v0*a*x, 2*v0*a, 2*v1*b*x, 2*v1*b, a*a, b*b, 1.)
        for i, d in enumerate(jacobian):
            gradient[i] += 2 * residual * d
    return loss/len(rows), [g/len(rows) for g in gradient]


def check_close(label, actual, expected, tolerance=2e-10):
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"{label}: got {actual:.17g}, expected {expected:.17g}")
    return abs(actual - expected)


def finite_difference(p, rows):
    gradient = objective(p, rows)[1]
    largest = 0.
    for i, g in enumerate(gradient):
        h = 1e-5 * max(1., abs(p[i]))
        left, right = p.copy(), p.copy()
        left[i] -= h
        right[i] += h
        estimate = (objective(right, rows)[0] - objective(left, rows)[0]) / (2*h)
        largest = max(largest, check_close(f"gradient[{i}]", estimate, g, 2e-7))
    return largest


def update(p, m, v, grad, step, algorithm):
    for i, g in enumerate(grad):
        if algorithm == "sgd":
            p[i] -= RATE * g
        else:
            m[i] = 0.9*m[i] + 0.1*g
            v[i] = 0.999*v[i] + 0.001*g*g
            direction = (m[i] / (1 - 0.9**step)) / (math.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
            if algorithm == "adamw":
                direction += 0.01 * p[i]
            p[i] -= RATE * direction


def start(binary, path, steps, algorithm, backend, data=DATA):
    return invoke(binary, "train", data, path, "--steps", steps, "--batch", BATCH,
                  "--seed", SEED, "--optimizer", algorithm, "--rate", RATE, "--backend", backend)


def resume(binary, old, new, steps, backend):
    return invoke(binary, "resume", old, new, "--steps", steps, "--backend", backend)


def trajectories(binary, tmp, rows):
    largest_weight_error = 0.
    losses = {}
    for algorithm in ("sgd", "adam", "adamw"):
        peers = {}
        for backend in ("interpreter", "vm"):
            base = tmp / f"{algorithm}-{backend}"
            current = base.with_suffix(".0")
            initial = reported_loss(start(binary, current, 0, algorithm, backend), 0)
            p = weights(binary, current)
            check_close("initial loss", initial, objective(p, rows)[0])
            fd_error = finite_difference(p, rows[:BATCH])
            m, v = [0.] * 7, [0.] * 7
            loss = initial
            for step in range(1, 7):
                offset = ((step - 1) * BATCH) % len(rows)
                grad = objective(p, rows[offset:offset+BATCH])[1]
                update(p, m, v, grad, step, algorithm)
                nxt = base.with_suffix(f".{step}")
                loss = reported_loss(resume(binary, current, nxt, 1, backend), step)
                for i, (actual, expected) in enumerate(zip(weights(binary, nxt), p)):
                    err = check_close(f"{algorithm}/{backend} step={step} p[{i}]", actual, expected)
                    largest_weight_error = max(largest_weight_error, err)
                check_close("whole dataset loss", loss, objective(p, rows)[0])
                current = nxt
            peers[backend] = current.read_bytes()
        losses[algorithm] = (initial, loss)
        if peers["interpreter"] != peers["vm"]:
            raise AssertionError(f"backend mismatch for {algorithm}")
    return fd_error, largest_weight_error, losses


def replay(binary, tmp, rows):
    finals = []
    for backend, other in (("interpreter", "vm"), ("vm", "interpreter")):
        full, halfway, resumed = [tmp / f"{backend}-{part}.mnt" for part in ("full","half","resumed")]
        loss = reported_loss(start(binary, full, 24, "adam", backend), 24)
        reported_loss(start(binary, halfway, 12, "adam", backend), 12)
        check_close("resumed loss", reported_loss(resume(binary, halfway, resumed, 12, other), 24), loss)
        snapshot = full.read_bytes()
        if resumed.read_bytes() != snapshot:
            raise AssertionError("full and resumed checkpoint differ")
        for mode in (backend, other):
            check_close("eval loss", reported_loss(invoke(binary, "eval", full, DATA, "--backend", mode), 24), loss)
        held_out = [(0., .5), (.125, .521484375), (.375, .599609375)]
        other_data = tmp / "evaluation.csv"
        other_data.write_text("".join(f"{x},{y}\n" for x, y in held_out), encoding="utf-8")
        predicted = objective(weights(binary, full), held_out)[0]
        check_close("independent held-out MSE",
                    reported_loss(invoke(binary, "eval", full, other_data, "--backend", other), 24),
                    predicted)
        if full.read_bytes() != snapshot:
            raise AssertionError("evaluation modified a checkpoint")
        check_close("final MSE", loss, objective(weights(binary, full), rows)[0])
        finals.append(snapshot)
    if finals[0] != finals[1]:
        raise AssertionError("the complete training trajectories diverged")
    initial = objective(weights(binary, tmp/"adam-vm.0"), rows)[0]
    if not loss < initial:
        raise AssertionError(f"loss did not decrease from {initial} to {loss}")
    return initial, loss


def negative_cases(binary, tmp):
    destination = tmp / "must-not-exist.mnt"
    for payload in (b"", b"0,NaN\n", b"1,inf\n", b"1,0,0\n", b"1,\xff\n"):
        data = tmp / "invalid.csv"
        data.write_bytes(payload)
        invoke(binary, "train", data, destination, "--steps", 1, "--batch", 1, "--seed", SEED,
               "--optimizer", "sgd", "--rate", RATE, "--backend", "vm", reject=True)
    original = (tmp / "vm-full.mnt").read_bytes()
    for payload in (original[:-1], original+b"\0", b"bad!"+original[4:]):
        model = tmp / "invalid.mnt"
        model.write_bytes(payload)
        invoke(binary, "resume", model, destination, "--steps", 1, "--backend", "vm", reject=True)
    if destination.exists():
        raise AssertionError("rejected run left a checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve(strict=True)
    with DATA.open(newline="", encoding="utf-8") as f:
        rows = [(float(x), float(y)) for x, y in csv.reader(f)]
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        fd, delta, losses = trajectories(binary, tmp, rows)
        initial, final = replay(binary, tmp, rows)
        negative_cases(binary, tmp)
    print(f"seed={SEED} batch={BATCH} 3 optimizers x 2 backends x 6 steps x 7 parameters")
    print(f"max weight error={delta:.8g}; initial batch max finite-difference error={fd:.8g}")
    for mode, (start_loss, stop_loss) in losses.items():
        print(f"{mode} 6-step full-dataset MSE: {start_loss:.12g} -> {stop_loss:.12g}")
    print(f"24-step Adam full-dataset MSE: {initial:.12g} -> {final:.12g}")
    print("Full, split and cross-backend checkpoints agree byte for byte. Negative cases passed.")


if __name__ == "__main__":
    main()

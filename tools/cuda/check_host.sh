#!/usr/bin/env bash
# Run from the repository root after building mn. Test driver stays in a tempdir.
set -eu
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
cp "${1:-target/debug/mn}" "$temp/mn"
g++ -std=c++17 -Wall -Wextra -Werror tools/cuda/worker.cpp -ldl -o "$temp/mn-cuda-worker"
g++ -std=c++17 -Wall -Wextra -Werror -shared -fPIC -ffp-contract=off tools/cuda/test_driver.cpp -o "$temp/libcuda.so.1"
cat > "$temp/ops.mn" <<'MN'
import std::tensor as t;
fn main() {
    let a = [[1.0,2.0],[3.0,4.0]];
    let b = [[5.0,6.0],[7.0,8.0]];
    print(a+b); print(a-b); print(a*b); print(a/b); print(a@b); print(t::sum(a));
}
MN
for input in examples/matmul.mn examples/matmul_mn.mn "$temp/ops.mn"; do
    "$temp/mn" run "$input" --backend vm > "$temp/oracle"
    LD_LIBRARY_PATH="$temp" "$temp/mn" run "$input" --backend cuda > "$temp/out"
    cmp "$temp/oracle" "$temp/out"
done
for lang in en mn; do
    if LD_LIBRARY_PATH="$temp" MN_TEST_SYNC_FAIL=1 "$temp/mn" run examples/matmul.mn --backend cuda --lang "$lang" > "$temp/out" 2>"$temp/error"; then exit 1; fi
    grep -q E_CUDA "$temp/error"
    test ! -s "$temp/out"
done
for budget in 0 95 -1 12x 18446744073709551616; do
    if MN_CUDA_BUDGET_BYTES="$budget" LD_LIBRARY_PATH="$temp" "$temp/mn" run examples/matmul.mn --backend cuda >"$temp/out" 2>"$temp/error"; then exit 1; fi
    test ! -s "$temp/out"
    grep -q E_CUDA "$temp/error"
done
MN_CUDA_BUDGET_BYTES=96 LD_LIBRARY_PATH="$temp" "$temp/mn" run examples/matmul.mn --backend cuda > "$temp/out"
"$temp/mn" run examples/matmul.mn --backend vm > "$temp/oracle"
cmp "$temp/out" "$temp/oracle"
if MN_CUDA_DEVICE=1 LD_LIBRARY_PATH="$temp" "$temp/mn" run examples/matmul.mn --backend cuda >"$temp/out" 2>"$temp/error"; then exit 1; fi
grep -q E_CUDA "$temp/error"
for failure in MN_TEST_OOM MN_TEST_SYNC_FAIL; do
    rm -f "$temp/closed"
    if env "$failure=1" MN_TEST_CONTEXT_LOG="$temp/closed" LD_LIBRARY_PATH="$temp" "$temp/mn" run examples/matmul.mn --backend cuda >"$temp/out" 2>"$temp/error"; then exit 1; fi
    grep -q E_CUDA "$temp/error"
    test ! -s "$temp/out"
    test "$(cat "$temp/closed")" = closed
done
pids=()
for index in {1..8}; do
    LD_LIBRARY_PATH="$temp" "$temp/mn" run examples/matmul.mn --backend cuda >"$temp/out.$index" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for index in {1..8}; do cmp "$temp/oracle" "$temp/out.$index"; done

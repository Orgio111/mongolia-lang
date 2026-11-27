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

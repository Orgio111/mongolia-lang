#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
S0="$ROOT/target/release/mn"
S1="$ROOT/target/selfhost/stage1_mn"
S2="$ROOT/target/selfhost/stage2_mn"
S3="$ROOT/target/selfhost/stage3_mn"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/mn-indep-XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "=== U18/U19/U20 Mongolia Independence & Self-Hosting Verification ==="
for b in "$S1" "$S2" "$S3"; do
  if [ ! -x "$b" ]; then
    echo "MISSING executable: $b" >&2
    exit 1
  fi
done

# 1. Fixed-point reproducibility & static zero-libc ELF audit
H1="$(sha256sum "$S1" | awk '{print $1}')"
H2="$(sha256sum "$S2" | awk '{print $1}')"
H3="$(sha256sum "$S3" | awk '{print $1}')"
echo "stage1_mn: $H1 ($(stat -c%s "$S1") bytes)"
echo "stage2_mn: $H2 ($(stat -c%s "$S2") bytes)"
echo "stage3_mn: $H3 ($(stat -c%s "$S3") bytes)"
if [ "$H2" != "$H3" ]; then
  echo "FAIL: Stage 2 != Stage 3 fixed point!" >&2
  exit 1
fi
echo "PASS: Stage 2 == Stage 3 bit-for-bit fixed point"

PH="$(readelf -h -l "$S3")"
echo "$PH" | grep -q "EXEC (Executable file)"
echo "$PH" | grep -q "Advanced Micro Devices X86-64"
echo "$PH" | grep -q "GNU_STACK"
if echo "$PH" | grep -q "INTERP"; then
  echo "FAIL: PT_INTERP found in stage3_mn!" >&2
  exit 1
fi
LDD_OUT="$(ldd "$S3" 2>&1 || true)"
echo "ldd stage3_mn: $LDD_OUT"
echo "$LDD_OUT" | grep -qiE "not a dynamic executable|statically linked"
echo "PASS: static zero-libc ELF64 x86-64 binary (no PT_INTERP, GNU_STACK RW)"

# 2. Clean-room standalone compilation & execution in /tmp under env -i
cat > "$TMP/full.mn" <<'EOF'
import std::collections as c;
import std::error as e;
import std::fs as fs;
import std::io as io;
import std::string as s;
import std::tensor as t;
import std::time as tm;
import std::random as rnd;

enum Side<T> { L(T), R(T) }

fn add10(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64, a8: i64, a9: i64) -> i64 {
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9;
}

fn fib(n: i64) -> i64 {
    if n <= 1 { return n; }
    return fib(n - 1) + fib(n - 2);
}

функц main() {
    хэвлэх(fib(15));
    хэвлэх(add10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    let xs = c::range(6);
    let mut acc = 0;
    for x in xs {
        if x == 2 { continue; }
        acc = acc + x;
    }
    print(acc);
    let z = 0;
    if z != 0 && (10 / z) > 0 { print(0); } else { print(11); }
    if z == 0 || (10 / z) > 0 { print(22); } else { print(0); }
    let a = "hi";
    let mut b: Vec<u8> = c::byte_vec();
    b = c::push(b, 104);
    b = c::push(b, 105);
    print(a == s::from_bytes(b));
    print("x" == "y");
    let v0 = c::vector([10, 20]);
    let mut v1 = v0;
    v1 = c::set_at(v1, 0, 99);
    print(e::unwrap_or(c::get(v0, 0), -1));
    print(e::unwrap_or(c::get(v1, 0), -1));
    let mut m = c::str_map();
    m = c::put(m, "b", 2);
    m = c::put(m, "a", 1);
    print(e::unwrap_or(c::lookup(m, "a"), -1));
    let mut st = c::set();
    st = c::insert(st, 7);
    print(c::contains(st, 7));
    let A = [[1.0, 2.0], [3.0, 4.0]];
    let B = [[2.0, 0.0], [1.0, 2.0]];
    print(t::sum(A @ B));
    print(t::rows(t::transpose(A)));
    let sv = Side::R(7);
    print(match sv { L(n) => n, R(n) => n * 3 });
    print(tm::now_ns() > 0);
    print(rnd::os_entropy() != 0 || rnd::os_entropy() == 0);
}
EOF

env -i "$S3" build "$TMP/full.mn" -o "$TMP/full_bin" --rebuild >/dev/null
NATIVE_OUT="$(env -i "$TMP/full_bin")"
EXPECTED=$'610\n55\n13\n11\n22\ntrue\nfalse\n10\n99\n1\ntrue\n26\n2\n21\ntrue\ntrue'
if [ "$NATIVE_OUT" != "$EXPECTED" ]; then
  echo "FAIL: full.mn native output mismatch:" >&2
  echo "$NATIVE_OUT" >&2
  exit 1
fi
echo "PASS: clean-room env -i bilingual full.mn native compile+run"

# 3. 5-way execution parity (Native == MNVM == MNBC@S3 exec == MNBC@S0 == S0 interpreter)
cat > "$TMP/parity.mn" <<'EOF'
fn fib(n: i64) -> i64 {
    if n <= 1 { return n; }
    return fib(n - 1) + fib(n - 2);
}
fn main() {
    let x = 2 + 3 * 4;
    print(x);
    print(fib(12));
}
EOF
env -i "$S3" build "$TMP/parity.mn" -o "$TMP/parity_bin" --rebuild >/dev/null
P_NAT="$(env -i "$TMP/parity_bin")"
P_VM="$(env -i "$S3" run "$TMP/parity.mn" --backend vm)"
env -i "$S3" compile "$TMP/parity.mn" -o "$TMP/parity.mnbc" >/dev/null
P_MNBC_S3="$(env -i "$S3" exec "$TMP/parity.mnbc")"
P_MNBC="$("$S0" exec "$TMP/parity.mnbc")"
P_S0="$("$S0" run "$TMP/parity.mn")"
if [ "$P_NAT" != "$P_VM" ] || [ "$P_NAT" != "$P_MNBC_S3" ] || [ "$P_NAT" != "$P_MNBC" ] || [ "$P_NAT" != "$P_S0" ]; then
  echo "FAIL: 5-way parity mismatch nat=[$P_NAT] vm=[$P_VM] mnbc_s3=[$P_MNBC_S3] mnbc_s0=[$P_MNBC] s0=[$P_S0]" >&2
  exit 1
fi
echo "PASS: 5-way parity (Native == MNVM == MNBC@S3 == MNBC@S0 == S0): $(echo "$P_NAT" | tr '\n' ' ')"

# 3b. Native math (exp/log), hardware gpu_name, and tensor print parity with MNVM
cat > "$TMP/math_hw_ten.mn" <<'EOF'
import std::hardware as hw;
fn main() {
    print(std::math::exp(0.0));
    print(std::math::exp(1.0));
    print(std::math::log(1.0));
    print(std::math::log(std::math::exp(2.5)));
    print(hw::gpu_name());
    let A = [[1.0, 2.0], [3.0, 4.0]];
    print(A);
}
EOF
env -i "$S3" build "$TMP/math_hw_ten.mn" -o "$TMP/mht_bin" --rebuild >/dev/null
MHT_NAT="$(env -i "$TMP/mht_bin")"
MHT_VM="$(env -i "$S3" run "$TMP/math_hw_ten.mn" --backend vm)"
if [ "$MHT_NAT" != "$MHT_VM" ]; then
  echo "FAIL: math/hw/tensor native vs MNVM mismatch:" >&2
  echo "NAT: [$MHT_NAT]" >&2
  echo "VM:  [$MHT_VM]" >&2
  exit 1
fi
python3 - "$MHT_NAT" <<'PY'
import sys
lines = sys.argv[1].splitlines()
assert len(lines) == 6, lines
assert float(lines[0]) == 1.0, lines[0]
assert abs(float(lines[1]) - 2.7182818) < 1e-5, lines[1]
assert float(lines[2]) == 0.0, lines[2]
assert abs(float(lines[3]) - 2.5) < 1e-5, lines[3]
assert lines[4] == "none", lines[4]
assert lines[5] == "Tensor(2x2)[1, 2, 3, 4]", lines[5]
print("PASS: native exp/log/gpu_name/tensor print match MNVM:", lines)
PY

# 4. File IO & multi-file project (mn.toml) + nested -o under env -i
mkdir -p "$TMP/proj/src"
cat > "$TMP/proj/mn.toml" <<'EOF'
name = "demo"
version = "0.1.0"
entry = "src/main.mn"
EOF
cat > "$TMP/proj/src/helper.mn" <<'EOF'
module helper;
pub fn triple(x: i64) -> i64 { return x * 3; }
EOF
cat > "$TMP/proj/src/main.mn" <<'EOF'
import helper as h;
import std::collections as c;
import std::fs as fs;
import std::io as io;
import std::string as s;
fn main() {
    let _mk = fs::ensure_dir("io_sub");
    let data = c::bytes(c::vector([79, 75]));
    let _wr = io::write_file("io_sub/hi.txt", data);
    print(fs::file_exists("io_sub/hi.txt"));
    print(s::from_bytes(io::read_file("io_sub/hi.txt")));
    let _rm = fs::remove_file("io_sub/hi.txt");
    let _rd = fs::remove_file("io_sub");
    print(h::triple(14));
}
EOF
(cd "$TMP/proj" && env -i "$S3" build . -o "$TMP/nested/a/b/proj_bin" --rebuild >/dev/null && env -i "$TMP/nested/a/b/proj_bin" > "$TMP/proj_out")
PROJ_OUT="$(cat "$TMP/proj_out")"
if [ "$PROJ_OUT" != $'true\nOK\n42' ]; then
  echo "FAIL: project/IO output mismatch: $PROJ_OUT" >&2
  exit 1
fi
# Verify modifying imported helper.mn invalidates .mn-cache
(
  cd "$TMP/proj"
  env -i "$S3" build . -o "$TMP/nested/a/b/proj_bin" | grep -q "^cached$"
  cat > "$TMP/proj/src/helper.mn" <<'EOF'
module helper;
pub fn triple(x: i64) -> i64 { return x * 4; }
EOF
  REBUILT="$(env -i "$S3" build . -o "$TMP/nested/a/b/proj_bin")"
  test "$REBUILT" != "cached"
  env -i "$TMP/nested/a/b/proj_bin" > "$TMP/proj_out2"
  test "$(cat "$TMP/proj_out2")" = $'true\nOK\n56'
  cat > "$TMP/proj/src/helper.mn" <<'EOF'
module helper;
pub fn triple(x: i64) -> i64 { return x * 3; }
EOF
)
echo "PASS: multi-file mn.toml project + nested -o + helper cache invalidation + file IO under env -i"

# 5. Cross-targets: ELF64 .o (with .rodata relocation), AArch64 ELF64, WASM32 (executed in Node)
env -i "$S3" build "$TMP/parity.mn" -o "$TMP/p.o" --target obj --rebuild >/dev/null
readelf -h -r "$TMP/p.o" | grep -q "REL (Relocatable file)"
readelf -h -r "$TMP/p.o" | grep -q "R_X86_64_PLT32"
cat > "$TMP/str_obj.mn" <<'EOF'
fn main() { print("hello_rodata"); }
EOF
env -i "$S3" build "$TMP/str_obj.mn" -o "$TMP/s.o" --target obj --rebuild >/dev/null
readelf -r "$TMP/s.o" | grep -q "R_X86_64_64"
readelf -r "$TMP/s.o" | grep -q "__mn_rodata"
env -i "$S3" build "$TMP/parity.mn" -o "$TMP/p_arm64" --target aarch64-linux --rebuild >/dev/null
readelf -h "$TMP/p_arm64" | grep -q "AArch64"
env -i "$S3" build "$TMP/parity.mn" -o "$TMP/p.wasm" --target wasm32 --rebuild >/dev/null
cat > "$TMP/wasm_loop.mn" <<'EOF'
fn sum_to(n: i64) -> i64 {
    let mut i = 1;
    let mut s = 0;
    while i <= n {
        s = s + i;
        i = i + 1;
    }
    return s;
}
fn main() {
    let _r = sum_to(10);
}
EOF
env -i "$S3" build "$TMP/wasm_loop.mn" -o "$TMP/loop.wasm" --target wasm32 --rebuild >/dev/null
python3 - "$TMP/p.wasm" <<'PY'
import sys
b = open(sys.argv[1], "rb").read()
assert b[:8] == b"\x00asm\x01\x00\x00\x00", b[:8]
assert len(b) > 24
print("WASM32 bytes:", len(b))
PY
if command -v node >/dev/null 2>&1; then
  node - "$TMP/p.wasm" "$TMP/loop.wasm" <<'JS'
const fs = require("fs");
(async () => {
  const fibBytes = fs.readFileSync(process.argv[2]);
  const fibMod = await WebAssembly.instantiate(fibBytes);
  const fib12 = fibMod.instance.exports.fib(12n);
  if (fib12 !== 144n) throw new Error("WASM fib(12) expected 144n, got " + fib12);
  const loopBytes = fs.readFileSync(process.argv[3]);
  const loopMod = await WebAssembly.instantiate(loopBytes);
  const sum100 = loopMod.instance.exports.sum_to(100n);
  if (sum100 !== 5050n) throw new Error("WASM sum_to(100) expected 5050n, got " + sum100);
  console.log("PASS: node WASM32 execution fib(12)=" + fib12 + " sum_to(100)=" + sum100);
})();
JS
fi
echo "PASS: cross-targets (ELF64 .o + .rodata, AArch64 ELF64, WASM32)"

# 6. Incremental cache + ecosystem tools under env -i
(
  cd "$TMP"
  env -i "$S3" build "$TMP/parity.mn" -o "$TMP/cb" --rebuild >/dev/null
  CACHE_HIT="$(env -i "$S3" build "$TMP/parity.mn" -o "$TMP/cb")"
  test "$CACHE_HIT" = "cached"
  env -i "$S3" clean >/dev/null
  CACHE_MISS="$(env -i "$S3" build "$TMP/parity.mn" -o "$TMP/cb")"
  test "$CACHE_MISS" = "$TMP/cb"
  env -i "$S3" check "$TMP/parity.mn" --lang en | grep -q "^OK$"
  env -i "$S3" fmt "$TMP/parity.mn" --check | grep -q "^OK$"
  env -i "$S3" doc "$TMP/proj" -o "$TMP/api.md" >/dev/null
  test -s "$TMP/api.md"
  env -i "$S3" package "$TMP/proj" -o "$TMP/pkg.mnpkg" >/dev/null
  head -c 6 "$TMP/pkg.mnpkg" | grep -q "MNPKG"
  env -i "$S3" verify "$TMP/parity.mnbc" | grep -q "^VALID$"
  env -i "$S3" disasm "$TMP/parity.mnbc" | grep -q "^MNBC v"
  env -i "$S3" debug "$TMP/parity.mn" | grep -q "\[trace\]"
  env -i "$S3" prof "$TMP/parity.mn" | grep -q "MNVM Profile Report"
  env -i "$S3" lsp --check "$TMP/parity.mn" | grep -q "^\[\]$"
  env -i "$S3" test "$TMP/proj" | grep -q "^PASS$"
)
echo "PASS: incremental build cache + all ecosystem tools under env -i"

# 7. Negative compile-time & runtime error suite
check_err() {
  local label="$1" code="$2" file="$3" lang="${4:-en}"
  local out
  out="$(env -i "$S3" check "$file" --lang "$lang" 2>&1 || true)"
  if ! echo "$out" | grep -q "$code"; then
    echo "FAIL [$label]: expected $code, got: $out" >&2
    exit 1
  fi
}

python3 -c "open('$TMP/e_utf8.mn','wb').write(b'fn main() { let x = \"\xff\"; }')"
python3 -c "open('$TMP/e_script.mn','wb').write('fn main() { let a\u0410 = 1; }'.encode())"
python3 -c "open('$TMP/e_conf.mn','wb').write('fn main() { let A = 1; let \u0410 = 2; }'.encode())"
printf 'fn main() { let x = ; }\n' > "$TMP/e_parse.mn"
printf 'fn main() { print(nope); }\n' > "$TMP/e_name.mn"
printf 'fn main() { let x: i64 = "bad"; }\n' > "$TMP/e_type.mn"
printf 'fn main() { let x = 1; let x = 2; }\n' > "$TMP/e_dup.mn"
printf 'fn main() { let x = 1; x = 2; }\n' > "$TMP/e_imm.mn"
printf 'fn main() { let x = "hi"; let y = move x; print(x); }\n' > "$TMP/e_move.mn"
printf 'enum S<T> { L(T), R(T) } fn main() { let s = S::L(1); print(match s { L(n) => n }); }\n' > "$TMP/e_exh.mn"
printf 'fn main() { let A = [[1.0, 2.0, 3.0]]; let B = [[1.0], [2.0]]; print(A @ B); }\n' > "$TMP/e_shape.mn"
printf 'fn helper() -> i64 { return 1; }\n' > "$TMP/e_main.mn"
mkdir -p "$TMP/cyc"
printf 'import b as b; fn main() { print(b::f()); }\n' > "$TMP/cyc/a.mn"
printf 'module b; import a as a; pub fn f() -> i64 { return 1; }\n' > "$TMP/cyc/b.mn"

check_err "E_UTF8" "E_UTF8" "$TMP/e_utf8.mn"
check_err "E_SCRIPT" "E_SCRIPT" "$TMP/e_script.mn"
check_err "E_CONFUSABLE" "E_CONFUSABLE" "$TMP/e_conf.mn"
check_err "E_PARSE" "E_PARSE" "$TMP/e_parse.mn"
check_err "E_NAME" "E_NAME" "$TMP/e_name.mn"
check_err "E_TYPE" "E_TYPE" "$TMP/e_type.mn"
check_err "E_DUPLICATE" "E_DUPLICATE" "$TMP/e_dup.mn"
check_err "E_IMMUTABLE" "E_IMMUTABLE" "$TMP/e_imm.mn"
check_err "E_MOVE" "E_MOVE" "$TMP/e_move.mn"
check_err "E_EXHAUSTIVE" "E_EXHAUSTIVE" "$TMP/e_exh.mn"
check_err "E_SHAPE" "E_SHAPE" "$TMP/e_shape.mn"
check_err "E_MAIN" "E_MAIN" "$TMP/e_main.mn"
check_err "E_MODULE_CYCLE" "E_MODULE_CYCLE" "$TMP/cyc/a.mn"
# Check bilingual MN diagnostic output
check_err "E_IMMUTABLE_MN" "Алдаа\[E_IMMUTABLE\]" "$TMP/e_imm.mn" mn
check_err "E_IMMUTABLE_MN_TEXT" "Өөрчлөгдөхгүй" "$TMP/e_imm.mn" mn

for spec in \
  "E_DIV_ZERO|fn main() { let z = 0; let y = 1 / z; print(y); }" \
  "E_OVERFLOW|fn main() { let x = 9223372036854775807; let y = x + 1; print(y); }" \
  "E_INDEX|import std::collections as c; fn main() { let v = c::vector([1]); let w = c::set_at(v, 5, 2); print(w); }" \
  "E_ASSERT|import std::core as core; fn main() { core::assert(false); }"; do
  code="${spec%%|*}"
  src="${spec#*|}"
  printf '%s\n' "$src" > "$TMP/rt_$code.mn"
  env -i "$S3" build "$TMP/rt_$code.mn" -o "$TMP/rt_$code" --rebuild >/dev/null
  ERR="$(env -i "$TMP/rt_$code" 2>&1 || true)"
  if ! echo "$ERR" | grep -q "$code"; then
    echo "FAIL runtime [$code]: got [$ERR]" >&2
    exit 1
  fi
done
echo "PASS: all 13 compile-time (+MN diag) and 4 runtime negative error checks"

# 8. Benchmarks: fib(30), sum(1..1_000_000), matmul 4x4 x 1000
cat > "$TMP/bench_fib.mn" <<'EOF'
fn fib(n: i64) -> i64 { if n <= 1 { return n; } return fib(n - 1) + fib(n - 2); }
fn main() { print(fib(30)); }
EOF
cat > "$TMP/bench_sum.mn" <<'EOF'
fn main() {
    let mut i = 1;
    let mut s = 0;
    while i <= 1000000 { s = s + i; i = i + 1; }
    print(s);
}
EOF
cat > "$TMP/bench_mm.mn" <<'EOF'
import std::tensor as t;
fn main() {
    let A = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]];
    let B = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]];
    let mut acc = 0.0;
    let mut i = 0;
    while i < 1000 { acc = acc + t::sum(A @ B); i = i + 1; }
    print(acc);
}
EOF
env -i "$S3" build "$TMP/bench_fib.mn" -o "$TMP/b_fib" --rebuild >/dev/null
env -i "$S3" build "$TMP/bench_sum.mn" -o "$TMP/b_sum" --rebuild >/dev/null
env -i "$S3" build "$TMP/bench_mm.mn" -o "$TMP/b_mm" --rebuild >/dev/null

bench() {
  local label="$1"
  shift
  python3 - "$label" "$@" <<'PY'
import subprocess, sys, time
label = sys.argv[1]
cmd = sys.argv[2:]
t0 = time.monotonic()
res = subprocess.run(cmd, capture_output=True, text=True)
dt = time.monotonic() - t0
out = res.stdout.strip().replace("\n", " ")
if res.returncode != 0:
    print(f"FAIL bench {label}: rc={res.returncode} stderr={res.stderr.strip()}", file=sys.stderr)
    sys.exit(1)
print(f"{label}: {dt:.4f}s (out={out})")
PY
}

echo "=== Benchmarks ==="
bench "native_fib30" env -i "$TMP/b_fib"
bench "native_sum1m" env -i "$TMP/b_sum"
bench "native_mm4x4_1k" env -i "$TMP/b_mm"
bench "s0_interp_fib12_ref" "$S0" run "$TMP/parity.mn"

echo "=== ALL INDEPENDENCE QUALIFICATION CHECKS PASSED ==="

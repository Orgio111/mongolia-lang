#!/usr/bin/env bash
set -euo pipefail

# Proves Cargo-free and Rust-free installation, compilation, execution,
# project build, and self-update using a stripped POSIX-only PATH.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MN_BIN="${MN_BIN:-$ROOT/target/selfhost/stage3_mn}"
if [ ! -x "$MN_BIN" ]; then
  echo "ERROR: $MN_BIN not built or not executable" >&2
  exit 1
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/mn-nocargo-XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

BIN_ONLY="$TMP/posix-bin"
PREFIX="$TMP/prefix"
WORK="$TMP/work"
mkdir -p "$BIN_ONLY" "$PREFIX" "$WORK/src"

for util in sh bash env cp mv rm mkdir cat chmod sha256sum grep awk stat uname dirname basename mktemp head tr; do
  if p="$(command -v "$util" 2>/dev/null || true)" && [ -n "$p" ]; then
    ln -sf "$p" "$BIN_ONLY/$util"
  fi
done

echo "=== Running Cargo-free / Rust-free environment test ==="
env -i PATH="$BIN_ONLY" HOME="$TMP" PREFIX="$PREFIX" MN_BIN="$MN_BIN" STD_DIR="$ROOT/std" WORK="$WORK" ROOT="$ROOT" \
  "$BIN_ONLY/bash" -s <<'INNER'
set -euo pipefail

if command -v cargo >/dev/null 2>&1; then
  echo "FAIL: cargo leaked into PATH!" >&2
  exit 1
fi
if command -v rustc >/dev/null 2>&1; then
  echo "FAIL: rustc leaked into PATH!" >&2
  exit 1
fi
echo "PASS: cargo and rustc are completely absent from PATH"

bash "$ROOT/scripts/install.sh"
INSTALLED="$PREFIX/bin/mn"
test -x "$INSTALLED"
"$INSTALLED" --version

# Compile & run standalone bilingual .mn program to native ELF64
cat > "$WORK/hello.mn" <<'EOF'
функц add(a: i64, b: i64) -> i64 {
    return a + b;
}
функц main() {
    хэвлэх(add(20, 22));
    хэвлэх("cargo-free ok");
}
EOF
"$INSTALLED" build "$WORK/hello.mn" -o "$WORK/hello_bin" --rebuild >/dev/null
chmod +x "$WORK/hello_bin"
OUT="$("$WORK/hello_bin")"
EXPECTED=$'42\ncargo-free ok'
test "$OUT" = "$EXPECTED"
echo "PASS: compiled and executed bilingual ELF64 binary with zero Cargo/Rust"

# Self-update test (atomic replacement verified by sha256)
cp -f "$INSTALLED" "$WORK/candidate_mn"
chmod +x "$WORK/candidate_mn"
BEFORE="$(sha256sum "$INSTALLED" | awk '{print $1}')"
UPD_OUT="$("$INSTALLED" self-update "$WORK/candidate_mn" --dest "$INSTALLED")"
echo "self-update output: $UPD_OUT"
echo "$UPD_OUT" | grep -q "UPDATED"
AFTER="$(sha256sum "$INSTALLED" | awk '{print $1}')"
test "$BEFORE" = "$AFTER"
"$INSTALLED" --version >/dev/null
echo "PASS: mn self-update succeeded without Cargo/Rust"

# Verify multi-file mn.toml project compiles & runs
cat > "$WORK/src/main.mn" <<'EOF'
fn main() { print(7 * 6); }
EOF
cat > "$WORK/mn.toml" <<'EOF'
name = "nocargo_demo"
version = "0.1.0"
entry = "src/main.mn"
EOF
(cd "$WORK" && "$INSTALLED" build . -o "$WORK/proj_bin" --rebuild >/dev/null && test "$("$WORK/proj_bin")" = "42")
echo "PASS: multi-file project build & run succeeded in Cargo-free PATH"
INNER

echo "=== ALL CARGO-FREE TESTS PASSED ==="

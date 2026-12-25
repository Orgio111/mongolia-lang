#!/usr/bin/env bash
set -euo pipefail

# Cargo-free standalone installer for Mongolia (.mn).
# Installs the zero-libc self-hosted compiler binary (stage3_mn or MN_BIN)
# and the std/ library without requiring cargo or rustc.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
MN_BIN="${MN_BIN:-$ROOT/target/selfhost/stage3_mn}"
STD_DIR="${STD_DIR:-$ROOT/std}"

if [ ! -f "$MN_BIN" ]; then
  echo "ERROR: standalone mn binary not found at $MN_BIN" >&2
  exit 1
fi

mkdir -p "$PREFIX/bin" "$PREFIX/share/mn"
cp -f "$MN_BIN" "$PREFIX/bin/mn.tmp"
chmod 0755 "$PREFIX/bin/mn.tmp"
mv -f "$PREFIX/bin/mn.tmp" "$PREFIX/bin/mn"

if [ -d "$STD_DIR" ]; then
  rm -rf "$PREFIX/share/mn/std.tmp"
  cp -r "$STD_DIR" "$PREFIX/share/mn/std.tmp"
  rm -rf "$PREFIX/share/mn/std"
  mv -f "$PREFIX/share/mn/std.tmp" "$PREFIX/share/mn/std"
fi

echo "Installed mn to $PREFIX/bin/mn"
echo "Installed std to $PREFIX/share/mn/std"
"$PREFIX/bin/mn" --version

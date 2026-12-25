#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-0}"
export CARGO_INCREMENTAL=0

echo "=== Building Stage-0 Rust seed compiler (isolated bootstrap boundary) ==="
cargo build --release -p mn-cli --locked --manifest-path "$ROOT/Cargo.toml"

STAGE0="$ROOT/target/release/mn"
if [ ! -x "$STAGE0" ]; then
  echo "FAIL: Stage-0 binary missing: $STAGE0" >&2
  exit 1
fi
echo "Stage-0 built: $STAGE0 ($("$STAGE0" --version))"
echo "SHA-256: $(sha256sum "$STAGE0" | awk '{print $1}')"

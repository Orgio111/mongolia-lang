#!/usr/bin/env bash
set -euo pipefail

# Deterministic clean-room build & reproducibility check for the self-hosted
# Mongolia compiler (Stage-0 -> Stage-1 -> Stage-2 -> Stage-3) across two
# independent temporary directories with different path lengths.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE0="$ROOT/target/release/mn"
EPOCH="${SOURCE_DATE_EPOCH:-1700000000}"

if [ ! -x "$STAGE0" ]; then
  echo "Building Stage-0 seed compiler..."
  bash "$ROOT/scripts/build_stage0.sh"
fi

TMP_BASE="$(mktemp -d "${TMPDIR:-/tmp}/mn-cr-XXXXXX")"
TREE_A="$TMP_BASE/a"
TREE_B="$TMP_BASE/longer-independent-clean-room-tree-b"
trap 'rm -rf "$TMP_BASE"' EXIT

build_tree() {
  local dir="$1"
  mkdir -p "$dir/target/selfhost"
  cp -a "$ROOT/selfhost" "$dir/selfhost"
  cp -a "$ROOT/std" "$dir/std"
  (
    cd "$dir"
    # Stage-1 built via Stage-0 seed compiler in sanitized environment
    env -i PATH="/usr/bin:/bin" SOURCE_DATE_EPOCH="$EPOCH" LC_ALL=C TZ=UTC \
      "$STAGE0" bootstrap selfhost/src/main.mn --root . -- \
      build selfhost/src/main.mn -o target/selfhost/stage1_mn --rebuild >/dev/null
    chmod +x target/selfhost/stage1_mn
    # Stage-2 built by Stage-1 (self-hosted) with empty env + SOURCE_DATE_EPOCH
    env -i SOURCE_DATE_EPOCH="$EPOCH" LC_ALL=C TZ=UTC \
      ./target/selfhost/stage1_mn build selfhost/src/main.mn -o target/selfhost/stage2_mn --rebuild >/dev/null
    chmod +x target/selfhost/stage2_mn
    # Stage-3 built by Stage-2 (fixed point) with empty env + SOURCE_DATE_EPOCH
    env -i SOURCE_DATE_EPOCH="$EPOCH" LC_ALL=C TZ=UTC \
      ./target/selfhost/stage2_mn build selfhost/src/main.mn -o target/selfhost/stage3_mn --rebuild >/dev/null
    chmod +x target/selfhost/stage3_mn
  )
}

echo "=== Clean-Room Build A ($TREE_A) ==="
build_tree "$TREE_A"
echo "=== Clean-Room Build B ($TREE_B) ==="
build_tree "$TREE_B"

HA1="$(sha256sum "$TREE_A/target/selfhost/stage1_mn" | awk '{print $1}')"
HA2="$(sha256sum "$TREE_A/target/selfhost/stage2_mn" | awk '{print $1}')"
HA3="$(sha256sum "$TREE_A/target/selfhost/stage3_mn" | awk '{print $1}')"
HB2="$(sha256sum "$TREE_B/target/selfhost/stage2_mn" | awk '{print $1}')"
HB3="$(sha256sum "$TREE_B/target/selfhost/stage3_mn" | awk '{print $1}')"

echo "Build A stage1: $HA1 ($(stat -c%s "$TREE_A/target/selfhost/stage1_mn") bytes)"
echo "Build A stage2: $HA2 ($(stat -c%s "$TREE_A/target/selfhost/stage2_mn") bytes)"
echo "Build A stage3: $HA3 ($(stat -c%s "$TREE_A/target/selfhost/stage3_mn") bytes)"
echo "Build B stage2: $HB2 ($(stat -c%s "$TREE_B/target/selfhost/stage2_mn") bytes)"
echo "Build B stage3: $HB3 ($(stat -c%s "$TREE_B/target/selfhost/stage3_mn") bytes)"

if [ "$HA2" != "$HA3" ]; then
  echo "FAIL: Build A Stage-2 != Stage-3" >&2
  exit 1
fi
if [ "$HB2" != "$HB3" ]; then
  echo "FAIL: Build B Stage-2 != Stage-3" >&2
  exit 1
fi
if [ "$HA3" != "$HB3" ]; then
  echo "FAIL: Independent clean-room builds differ (A != B)" >&2
  exit 1
fi

# Refresh repo target/selfhost/ artifacts if requested
if [ "${UPDATE_TARGET:-0}" = "1" ]; then
  mkdir -p "$ROOT/target/selfhost"
  cp -f "$TREE_A/target/selfhost/stage1_mn" "$ROOT/target/selfhost/stage1_mn"
  cp -f "$TREE_A/target/selfhost/stage2_mn" "$ROOT/target/selfhost/stage2_mn"
  cp -f "$TREE_A/target/selfhost/stage3_mn" "$ROOT/target/selfhost/stage3_mn"
  chmod +x "$ROOT/target/selfhost/stage1_mn" "$ROOT/target/selfhost/stage2_mn" "$ROOT/target/selfhost/stage3_mn"
fi

echo "PASS: Clean-room reproducible fixed point verified (HA2 == HA3 == HB2 == HB3 == $HA3)"

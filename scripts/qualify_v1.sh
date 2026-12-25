#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MN="./target/release/mn"
if [[ ! -x "$MN" ]]; then
  echo "Missing $MN; run cargo build --release --workspace --offline" >&2
  exit 1
fi

echo "[1/7] Compiler profile benchmark..."
TMP_BENCH="$(mktemp /tmp/mn-qualify-XXXXXX.mn)"
trap 'rm -f "$TMP_BENCH"' EXIT
cat <<'EOF' > "$TMP_BENCH"
fn fib(n: i64) -> i64 {
    if n <= 1 { return n; }
    return fib(n - 1) + fib(n - 2);
}
fn main() {
    print(fib(15));
}
EOF
PROFILE_JSON="$($MN profile "$TMP_BENCH" --json)"
BENCH_JSON="$($MN bench "$TMP_BENCH" --iters 20 --json)"

echo "[2/7] Self-hosting fixed-point hash check..."
S2_HASH="$(sha256sum target/selfhost/stage2_mn | awk '{print $1}')"
S3_HASH="$(sha256sum target/selfhost/stage3_mn | awk '{print $1}')"
S3_BYTES="$(stat -c '%s' target/selfhost/stage3_mn)"
if [[ "$S2_HASH" != "$S3_HASH" ]]; then
  echo "ERROR: Stage-2 ($S2_HASH) != Stage-3 ($S3_HASH)" >&2
  exit 1
fi

echo "[3/7] CPU SIMD & BitNet 1.58 benchmark..."
BITNET_OUT="$($MN ai bitnet-bench)"

echo "[4/7] Transformer training demo (40 steps)..."
TRAIN_OUT="$($MN ai train-demo --steps 40)"

echo "[5/7] 4-rank TCP Ring-AllReduce DDP check..."
DDP_OUT="$($MN ai ddp-verify)"

echo "[6/7] GPU & AI release test suites..."
GPU_TEST_OUT="$(cargo test -p mn-gpu --release --offline -- --nocapture 2>&1)"
AI_TEST_OUT="$(cargo test -p mn-ai --release --offline -- --nocapture 2>&1)"
SIMD_TEST_OUT="$(cargo test -p mn-core --release --test phase2_simd --offline -- --nocapture 2>&1)"

echo "[7/7] Release archive double-build reproducibility + Ed25519 signature..."
python3 scripts/release/build_v1_release.py --verify-reproducible >/dev/null
REPRO_JSON="$(cat benchmarks/v1_release_reproducibility.json)"

export PROFILE_JSON BENCH_JSON S2_HASH S3_HASH S3_BYTES BITNET_OUT TRAIN_OUT DDP_OUT
export GPU_TEST_OUT AI_TEST_OUT SIMD_TEST_OUT REPRO_JSON
python3 - <<'PY'
import json, os, re
from pathlib import Path

root = Path(".")
profile = json.loads(os.environ["PROFILE_JSON"])
bench = json.loads(os.environ["BENCH_JSON"])
repro = json.loads(os.environ["REPRO_JSON"])
gpu_line = next((l for l in os.environ["GPU_TEST_OUT"].splitlines() if "GEMM" in l or "resident" in l), "")
ai_bitnet = next((l for l in os.environ["AI_TEST_OUT"].splitlines() if "BitNet 1.58" in l), "")
ai_tr = next((l for l in os.environ["AI_TEST_OUT"].splitlines() if "Transformer convergence" in l), "")
ai_ql = next((l for l in os.environ["AI_TEST_OUT"].splitlines() if "QLoRA" in l), "")
ai_qd = next((l for l in os.environ["AI_TEST_OUT"].splitlines() if "SQNR" in l), "")
simd_line = next((l for l in os.environ["SIMD_TEST_OUT"].splitlines() if "speedup" in l), "")

data = {
    "version": "1.0.0",
    "compiler_profile": profile,
    "compiler_bench": bench,
    "selfhost": {
        "stage2_sha256": os.environ["S2_HASH"],
        "stage3_sha256": os.environ["S3_HASH"],
        "stage3_bytes": int(os.environ["S3_BYTES"]),
        "equal": os.environ["S2_HASH"] == os.environ["S3_HASH"],
    },
    "simd_release": simd_line.strip(),
    "gpu_suite_note": gpu_line.strip(),
    "ai_cli": {
        "bitnet_bench": os.environ["BITNET_OUT"].strip(),
        "train_demo_40": os.environ["TRAIN_OUT"].strip(),
        "ddp_verify": os.environ["DDP_OUT"].strip(),
    },
    "ai_release_suite": {
        "bitnet": ai_bitnet.strip(),
        "transformer": ai_tr.strip(),
        "qlora": ai_ql.strip(),
        "quant_distill": ai_qd.strip(),
    },
    "release_reproducibility": repro,
}

(root / "benchmarks/v1_qualification.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

md = f"""# Mongolia v1.0.0 Qualification Report

- **Version:** `1.0.0`
- **Self-Hosting Fixed-Point (`Stage-2 == Stage-3`):** `{data['selfhost']['equal']}` (`{data['selfhost']['stage3_bytes']}` bytes)
  - SHA-256: `{data['selfhost']['stage3_sha256']}`
- **Compiler Profile (`fib(15)`):** lex `{profile['lex_us']} us`, parse `{profile['parse_us']} us`, check `{profile['typecheck_us']} us`, IR `{profile['ir_lower_us']} us`, compile `{profile['compile_mnbc_us']} us`, VM `{profile['exec_vm_us']} us`, MNBC `{profile['mnbc_bytes']} B`
- **Compiler Bench (`fib(15)`, 20 iters):** min `{bench['min_ms']} ms`, mean `{bench['mean_ms']} ms`, `{bench['ops_per_sec']} ops/s`
- **CPU SIMD (`phase2_simd` release):** `{data['simd_release']}`
- **BitNet 1.58 CLI:** `{data['ai_cli']['bitnet_bench']}`
- **Transformer Convergence (40 steps):** `{data['ai_cli']['train_demo_40']}`
- **4-Rank TCP Ring-AllReduce DDP:** `{data['ai_cli']['ddp_verify']}`
- **AI Suite Metrics:**
  - `{data['ai_release_suite']['transformer']}`
  - `{data['ai_release_suite']['qlora']}`
  - `{data['ai_release_suite']['bitnet']}`
  - `{data['ai_release_suite']['quant_distill']}`
- **Release Double-Build Reproducibility (`SOURCE_DATE_EPOCH={repro['source_date_epoch']}`):**
  - Equal (`build_A == build_B`): `{repro['equal']}`
  - Ed25519 Signature Verified: `{repro['signature_verified']}`
  - `tar.gz`: `{repro['tar_gz_bytes']}` B, SHA-256 `{repro['tar_gz_sha256']}`
  - `zip`: `{repro['zip_bytes']}` B, SHA-256 `{repro['zip_sha256']}`
"""
(root / "benchmarks/V1_QUALIFICATION.md").write_text(md, encoding="utf-8")
print("Wrote benchmarks/v1_qualification.json and benchmarks/V1_QUALIFICATION.md")
PY

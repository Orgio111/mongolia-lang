#!/usr/bin/env bash
# Real GPU smoke: use subprocess environments so precision never leaks into FP32 tests.
set -euo pipefail
: "${MN_CUDA_WORKER:?set MN_CUDA_WORKER to the matching MNG4 worker}"
umask 077
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cli=target/release/mn-train
data=data/tiny_test.txt
opts=(--backend cuda-full --accum 2 --clip 0.01)
for mode in fp32 bf16 fp16; do
    export MN_NANO_PRECISION=$mode
    dir=$scratch/$mode
    mkdir "$dir"
    "$cli" nano-train "$data" "$dir/first.mn" --size smoke --steps 2 "${opts[@]}"
    "$cli" nano-eval "$dir/first.mn" "$data" --backend cuda-full > "$dir/eval"
    "$cli" nano-resume "$dir/first.mn" "$dir/split.mn" "$data" --steps 1 "${opts[@]}" > "$dir/update"
    "$cli" nano-train "$data" "$dir/full.mn" --size smoke --steps 3 "${opts[@]}"
    cmp "$dir/split.mn" "$dir/full.mn"
    # The same single document is consumed twice at fixed weights before the update.
    awk '/loss=/{for(i=1;i<=NF;i++)if($i~/^loss=[0-9]/)print substr($i,6)}' "$dir/eval" "$dir/update" > "$dir/loss"
    awk 'NR==1{x=$1} END{exit !(NR==2 && x==$1 && x>0)}' "$dir/loss"
    echo "$mode: replay and eval/update parity passed"
done
for mode in bf16 fp16; do
    ! cmp -s "$scratch/fp32/full.mn" "$scratch/$mode/full.mn" || exit 1
    awk 'NR==1{ref=$1} NR==3{d=$1-ref; print "smoke loss delta vs fp32:",d; exit !(d<0.005 && d> -0.005)}' "$scratch/fp32/loss" "$scratch/$mode/loss"
done
if MN_NANO_PRECISION=bad "$cli" nano-eval "$scratch/fp32/full.mn" "$data" --backend cuda-full > "$scratch/invalid" 2>&1; then exit 1; fi
grep -q 'MN_NANO_PRECISION' "$scratch/invalid"

#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || ! -x $1 || ! -f $1 ]]; then
    echo 'usage: bash scripts/release/nexus-smoke.sh PATH_TO_MN_TRAIN' >&2
    exit 2
fi
train=$1
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
data=$work/data.txt
printf 'abababab' > "$data"
"$train" nano-train "$data" "$work/start" --size tiny --backend cpu --steps 8
"$train" nano-resume "$work/start" "$work/resumed" "$data" --backend cpu --steps 8
"$train" nano-train "$data" "$work/full" --size tiny --backend cpu --steps 16
cmp "$work/resumed" "$work/full"
"$train" nano-eval "$work/resumed" "$data" --backend cpu
"$train" nano-generate "$work/resumed" ab --bytes 4
if "$train" nano-train "$data" "$work/rejected" --size tiny --backend cpu --steps 8 --budget-mib 1 >"$work/budget.log" 2>&1; then
    echo 'unexpected success with 1 MiB budget' >&2
    exit 1
fi
cat "$work/budget.log"
grep -Fq 'exceeds budget 1 MiB' "$work/budget.log"
[[ ! -e $work/rejected ]]

for mode in lora nf4; do
    "$train" adapter train "$mode" 0 20 "$work/$mode"
    "$train" adapter eval "$mode" 0 "$work/$mode"
done

printf '00101\n0111\n' > "$work/sequence.txt"
cp "$work/sequence.txt" "$work/soft.txt"
printf '%s\n' '-400 400 -400 400' >> "$work/soft.txt"
for mode in soft sequence; do
    "$train" distill train "$work/$mode.txt" 8 "$work/$mode"
    "$train" distill eval "$work/$mode.txt" "$work/$mode"
done
sha256sum "$work/full" "$work/start" > "$work/frozen"
head_train=("$train" head-adapter train "$work/full" "$data" 2 4)
"${head_train[@]}" 2 "$work/part" --teacher "$work/start"
"$train" head-adapter resume "$work/full" "$data" "$work/part" 2 "$work/split" --teacher "$work/start"
"${head_train[@]}" 4 "$work/direct" --teacher "$work/start"
cmp "$work/direct" "$work/split"
"$train" head-adapter eval "$work/full" "$data" "$work/direct" --teacher "$work/start"
if "$train" head-adapter eval "$work/full" "$data" "$work/direct" --teacher "$work/full" 2>"$work/mismatch"; then
    echo 'unexpected success with wrong teacher' >&2
    exit 1
fi
grep -Fq 'teacher checkpoint mismatch' "$work/mismatch"
sha256sum -c "$work/frozen"
echo 'NEXUS CPU smoke passed'

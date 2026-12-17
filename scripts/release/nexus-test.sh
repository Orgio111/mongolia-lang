#!/usr/bin/env bash
# From repository root: bash scripts/release/nexus-test.sh [candidate.zip]
set -euo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
stage=$tmp/stage
mkdir "$stage"
nexus() { bash scripts/release/nexus.sh "$1" "$stage" "${@:2}"; }
reject() {
    if nexus "$@" > "$tmp/log" 2>&1; then
        echo "unexpected success: $*" >&2
        exit 1
    fi
    echo "rejected: $*"
}
cp release/SBOM.spdx.json "$stage/"
git rev-parse HEAD > "$stage/SOURCE_COMMIT"
cp NEXUS_MODEL_CARD.md "$stage/"
nexus generate
cp "$stage/SHA256SUMS" "$tmp/reference"
touch "$stage/NEXUS_MODEL_CARD.md"
nexus generate
cmp "$tmp/reference" "$stage/SHA256SUMS"
nexus verify
for key in signer other; do
    ssh-keygen -q -t ed25519 -N '' -f "$tmp/$key"
    printf 'mongolia-release %s\n' "$(cat "$tmp/$key.pub")" > "$tmp/$key.allowed"
done
trust=$tmp/signer.allowed
reject verify "$trust"
nexus sign "$tmp/signer"
nexus verify "$trust"
reject verify "$tmp/other.allowed"
reject verify
reject generate
mv "$stage/SHA256SUMS.sig" "$tmp/good.sig"
printf 'invalid\n' > "$stage/SHA256SUMS.sig"
reject verify "$trust"
mv "$tmp/good.sig" "$stage/SHA256SUMS.sig"
touch "$stage/extra"
reject verify "$trust"
rm "$stage/extra"
printf 'corrupt\n' >> "$stage/NEXUS_MODEL_CARD.md"
reject verify "$trust"
# Recomputing the checksums must not make the original signature valid.
mv "$stage/SHA256SUMS.sig" "$tmp/good.sig"
reject sign "$tmp/other"
nexus generate
mv "$tmp/good.sig" "$stage/SHA256SUMS.sig"
reject verify "$trust"
rm "$stage/SHA256SUMS.sig"
nexus verify
mv "$stage/NEXUS_MODEL_CARD.md" "$tmp/card"
reject verify
mv "$tmp/card" "$stage/NEXUS_MODEL_CARD.md"
ln -s "$tmp/reference" "$stage/link"
reject generate
rm "$stage/link" "$stage/NEXUS_MODEL_CARD.md"
reject generate
if (($#)); then
    cp "$1" "$stage/"
    unzip -p "$1" BUILD.json > "$stage/BUILD.json"
    unzip -p "$1" SBOM.spdx.json > "$stage/SBOM.spdx.json"
    jq -r .source_commit "$stage/BUILD.json" > "$stage/SOURCE_COMMIT"
    nexus generate
    nexus verify
    printf '%040d\n' 0 > "$stage/SOURCE_COMMIT"
    reject generate
fi
echo 'NEXUS manifest tests passed'

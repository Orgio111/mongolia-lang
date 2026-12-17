#!/usr/bin/env bash
# Stage a flat directory of release files, including release/SBOM.spdx.json
# and SOURCE_COMMIT (git rev-parse HEAD). Keep keys and trust policy outside it.
set -euo pipefail
export LC_ALL=C
unset GLOBIGNORE
shopt -s nullglob dotglob

die() { echo "nexus: $*" >&2; exit 1; }
usage() {
    echo 'usage: nexus.sh generate DIR | sign DIR KEY | verify DIR [ALLOWED_SIGNERS]' >&2
    exit 2
}
case ${1-}:$# in
    generate:2|sign:3|verify:2|verify:3) ;;
    *) usage ;;
esac
root=$2
[[ -d $root && ! -L $root ]] || die 'expected a staging directory'
[[ $root == /* ]] || root=./$root
manifest=$root/SHA256SUMS
sig=$manifest.sig
for file in "$manifest" "$sig"; do
    [[ ! -L $file && ( ! -e $file || -f $file ) ]] || die "unsafe path: $file"
done

# Reconstruct rather than interpreting filenames from an untrusted checksum file.
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
payloads=0
for file in "$root"/*; do
    name=${file##*/}
    case $name in SHA256SUMS|SHA256SUMS.sig) continue ;; esac
    [[ $name =~ ^[A-Za-z0-9][A-Za-z0-9._+-]*$ && -f $file && ! -L $file ]] || die "unsafe artifact: $name"
    case $name in SOURCE_COMMIT|SBOM.spdx.json|BUILD.json) ;; *) ((++payloads)) ;; esac
    (cd -- "$root" && sha256sum -- "$name") >> "$tmp/sums"
done
((payloads)) || die 'no release payload'
grep -Ex '[0-9a-f]{40}' "$root/SOURCE_COMMIT" | cmp - "$root/SOURCE_COMMIT" || die 'invalid source commit'
commit=$(cat "$root/SOURCE_COMMIT")
[[ ${#commit} == 40 ]] || die 'expected one source commit'
jq -se 'length == 1 and (.[0] | .spdxVersion == "SPDX-2.3" and (.packages | type == "array" and length > 0))' "$root/SBOM.spdx.json" >/dev/null || die 'invalid SPDX inventory'

# build_binary.py records the digest of the executable, not of its ZIP.
archives=("$root"/mn-*.zip)
if [[ -f $root/BUILD.json ]] || ((${#archives[@]})); then
    ((${#archives[@]} == 1)) || die 'expected one binary candidate'
    archive=${archives[0]}
    unzip -p "$archive" BUILD.json | cmp - "$root/BUILD.json" || die 'build record mismatch'
    unzip -p "$archive" SBOM.spdx.json | cmp - "$root/SBOM.spdx.json" || die 'SBOM mismatch'
    binary=$(jq -ser --arg commit "$commit" --arg zip "${archive##*/}" '
        select(length == 1) | .[0] | select(.source_commit == $commit and
        ("mn-" + .version + "-" + .target + ".zip") == $zip and
        (.binary | test("^bin/[A-Za-z0-9._-]+\\z"))) | .binary' "$root/BUILD.json") || die 'invalid candidate provenance'
    unzip -p "$archive" "$binary" > "$tmp/binary"
    digest=$(sha256sum < "$tmp/binary")
    jq -e --arg sha "${digest%% *}" --argjson size "$(wc -c < "$tmp/binary")" '.sha256 == $sha and .bytes == $size' "$root/BUILD.json" >/dev/null || die 'binary mismatch'
fi

if [[ $1 == generate ]]; then
    [[ ! -e $sig ]] || die 'refusing to replace a signed manifest'
    mv -f -- "$tmp/sums" "$manifest"
    exit 0
fi
cmp "$tmp/sums" "$manifest" || die 'manifest does not match staged artifacts'
if [[ $1 == sign ]]; then
    sh "$(dirname -- "$0")/sign.sh" "$3" "$manifest"
elif (($# == 3)); then
    [[ -f $sig ]] || die 'signature required'
    ssh-keygen -Y verify -f "$3" -I mongolia-release -n mongolia-release -s "$sig" < "$tmp/sums"
elif [[ -e $sig ]]; then
    die 'signed manifest requires an external allowed-signers file'
else
    echo 'Checksums verified (unsigned; no authenticity guarantee)'
fi

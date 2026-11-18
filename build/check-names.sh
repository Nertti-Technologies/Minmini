#!/usr/bin/env bash
# Fails if a tracked file names a competing product. Describe the behaviour instead ("the reference
# implementation", "a native runtime"). Matching ignores case.
#
#   build/check-names.sh       check the index (what the next commit will contain)
#
# Exit codes: 0 clean, 1 names found, 2 git error.

set -euo pipefail

# Never allowed anywhere. Written with a character class so this file does not match itself.
readonly BANNED='llama[s]harp|o[l]lama|lm ?s[t]udio|onnx ?runtime[ ._-]?gen ?ai|onnxruntime-gen[a]i'

# The reference implementation and the engine it builds on: unavoidable integration data, so they
# may appear only in README.md, where the reference is credited.
readonly REFERENCE='llama[.-]c[p]p|bitnet[.-]c[p]p'
readonly REFERENCE_ALLOWED='README.md'

found=0

# Prints matching file:line locations; git grep exits 1 when nothing matches, higher on error.
matches() {
    local status=0 out
    out=$(git grep -n -i -E -e "$1" --cached -- "${@:2}") || status=$?
    if [ "$status" -gt 1 ]; then
        printf 'error: git grep failed with exit code %s\n' "$status" >&2
        exit 2
    fi
    [ -z "$out" ] || printf '%s\n' "$out"
}

while IFS= read -r hit; do
    [ -z "$hit" ] || { printf 'error: competitor name: %s\n' "$hit" >&2; found=$((found + 1)); }
done <<< "$(matches "$BANNED" .)"

while IFS= read -r hit; do
    [ -z "$hit" ] || { printf 'error: reference name outside %s: %s\n' "$REFERENCE_ALLOWED" "$hit" >&2; found=$((found + 1)); }
done <<< "$(matches "$REFERENCE" . ":(exclude)$REFERENCE_ALLOWED")"

if [ "$found" -gt 0 ]; then
    printf '%d competitor name(s) found. Describe the behaviour instead of naming the product.\n' "$found" >&2
    exit 1
fi
printf 'No competitor names in tracked files.\n'

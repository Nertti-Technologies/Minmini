#!/usr/bin/env bash
# Self-test for check-names.sh: plants names in throwaway repositories and expects the right result.

set -euo pipefail

readonly CHECK="$(cd "$(dirname "$0")" && pwd)/check-names.sh"
WORK=$(mktemp -d)
readonly WORK
trap 'rm -rf "$WORK"' EXIT
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
failures=0

# expect NAME EXIT_CODE FILE CONTENT
expect() {
    local dir got
    dir=$(mktemp -d "$WORK/repo.XXXXXX")
    git -C "$dir" init -q
    mkdir -p "$(dirname "$dir/$3")"
    printf '%s\n' "$4" > "$dir/$3"
    git -C "$dir" add "$3"
    set +e
    (cd "$dir" && "$CHECK" > /dev/null 2>&1)
    got=$?
    set -e
    if [ "$got" -ne "$2" ]; then
        printf 'FAIL %s: exit %s, want %s\n' "$1" "$got" "$2" >&2
        failures=$((failures + 1))
    else
        printf 'ok   %s\n' "$1"
    fi
}

# Names are assembled at run time so this file never matches the check itself.
o="Ol""lama"; s="Llama""Sharp"; l="llama"".cpp"
expect "clean file" 0 src/A.cs "// a native runtime"
expect "banned name, any case" 1 src/A.cs "// faster than ${o}"
expect "banned name in a test" 1 tests/B.cs "var x = \"${s}\";"
expect "reference name in the README" 0 README.md "Credits: ${l}"
expect "reference name in source" 1 src/A.cs "// ported from ${l}"

if [ "$failures" -gt 0 ]; then
    printf '%d self-test(s) failed.\n' "$failures" >&2
    exit 1
fi
printf 'All self-tests passed.\n'

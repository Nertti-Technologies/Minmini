#!/usr/bin/env bash
# Self-test for check-tracked-files.sh: plants each kind of problem in a throwaway repository and
# expects the check to fail with the right message, and to pass on a clean repository.
# Fake secrets are assembled at run time so this file never contains a matching pattern itself.

set -euo pipefail

readonly CHECK="$(cd "$(dirname "$0")" && pwd)/check-tracked-files.sh"
failures=0

new_repo() {
    local dir
    dir=$(mktemp -d)
    git -C "$dir" init -q
    git -C "$dir" config user.email test@example.invalid
    git -C "$dir" config user.name test
    git -C "$dir" config commit.gpgsign false
    printf 'clean\n' > "$dir/README.md"
    git -C "$dir" add README.md
    printf '%s\n' "$dir"
}

# expect NAME EXIT_CODE MESSAGE_FRAGMENT DIR [REV]
expect() {
    local name="$1" want="$2" fragment="$3" dir="$4" got output
    shift 4
    set +e
    output=$(cd "$dir" && "$CHECK" "$@" 2>&1)
    got=$?
    set -e
    if [ "$got" -ne "$want" ] || ! printf '%s' "$output" | grep -qF -- "$fragment"; then
        printf 'FAIL %s: exit %s (want %s), output:\n%s\n' "$name" "$got" "$want" "$output" >&2
        failures=$((failures + 1))
    else
        printf 'ok   %s\n' "$name"
    fi
    rm -rf "$dir"
}

plant() { # DIR PATH CONTENT
    mkdir -p "$(dirname "$1/$2")"
    printf '%s\n' "$3" > "$1/$2"
    git -C "$1" add -f "$2"
}

token36=$(printf 'a%.0s' $(seq 1 36))

d=$(new_repo); expect "clean index passes" 0 "Tracked files are clean" "$d"
d=$(new_repo); plant "$d" private/00-overview.md x; expect "private folder" 1 "private path is tracked: private/00-overview.md" "$d"
d=$(new_repo); plant "$d" CLAUDE.md x; expect "assistant instructions" 1 "private path is tracked: CLAUDE.md" "$d"
d=$(new_repo); plant "$d" docs/reviews/P0-code-review.md x; expect "review report" 1 "private path is tracked: docs/reviews/P0-code-review.md" "$d"
d=$(new_repo); plant "$d" models/tiny.GGUF x; expect "model file, any case" 1 "model file is tracked: models/tiny.GGUF" "$d"
d=$(new_repo); plant "$d" config/.env.local x; expect "env file" 1 "credential file is tracked: config/.env.local" "$d"
d=$(new_repo); plant "$d" signing.pfx x; expect "certificate file" 1 "credential file is tracked: signing.pfx" "$d"
d=$(new_repo); plant "$d" src/Settings.cs "var token = \"gh""p_${token36}\";"; expect "token in source" 1 "possible secret in src/Settings.cs" "$d"
d=$(new_repo); plant "$d" key.txt "-----BEGIN RSA PRIVATE"" KEY-----"; expect "private key block" 1 "possible secret in key.txt" "$d"
d=$(new_repo); head -c 1048577 /dev/zero > "$d/big.dat"; git -C "$d" add big.dat; expect "oversized file" 1 "file is larger than 1048576 bytes: big.dat" "$d"
d=$(new_repo); plant "$d" "dir with space/notes.md" x; expect "path with spaces is clean" 0 "Tracked files are clean" "$d"

# Commit mode: a secret added in one commit and removed in the next is still caught in the first.
d=$(new_repo)
plant "$d" app.cs "\"gh""p_${token36}\""; git -C "$d" commit -qm add
git -C "$d" rm -q app.cs; git -C "$d" commit -qm remove
expect "secret in an earlier commit" 1 "possible secret in HEAD~1:app.cs" "$d" HEAD~1 HEAD

d=$(new_repo); expect "bad revision is a usage error" 2 "not a commit" "$d" no-such-rev

if [ "$failures" -gt 0 ]; then
    printf '%d self-test(s) failed.\n' "$failures" >&2
    exit 1
fi
printf 'All self-tests passed.\n'

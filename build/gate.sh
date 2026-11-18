#!/usr/bin/env bash
# Local gate: run before every commit and before every push. CI runs these checks too, and adds the
# tracked-files self-test and more platforms (.github/workflows/ci.yml).
#
#   build/gate.sh
#
# 1. no private path, secret or model file is tracked, in the index or in any commit not yet pushed
# 2. no competitor name in a tracked file
# 3. THIRD-PARTY-NOTICES.txt matches what the shipped projects contain, and every licence is allowed
# 4. clean (non-incremental) build of both frameworks with warnings as errors
# 5. all tests on both frameworks
# 6. the three packages have the planned shape, version, contents and dependencies

set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n== %s\n' "$1"; }

step "Tracked files"
build/check-tracked-files.sh
# A file added in one local commit and deleted in the next is gone from the index but still in the
# commit that would be pushed. Commits already on a remote were checked before they were pushed.
unpushed=$(git rev-list HEAD --not --remotes)
if [ -n "$unpushed" ]; then
    build/check-tracked-files.sh $unpushed
fi

step "Competitor names"
build/check-names.sh

step "Third-party notices"
dotnet run build/notices.cs -- --check

step "Build"
dotnet build Minmini.slnx -c Release --no-incremental

step "Test"
dotnet test --solution Minmini.slnx -c Release --no-build

step "Packages"
build/check-packages.sh

# Parity tests need golden data kept outside the repository (decision 11); without it they are skipped.
if [ -z "${MINMINI_FIXTURES:-}" ]; then
    printf '\nNote: parity tests were skipped (MINMINI_FIXTURES is unset). A skip is not a pass at a phase gate.\n'
fi

printf '\nGate passed.\n'

#!/usr/bin/env bash
# Local gate: run before every commit. CI runs the same steps.
#
#   build/gate.sh
#
# 1. no private path, secret or model file is tracked
# 2. THIRD-PARTY-NOTICES.txt matches what the shipped projects contain, and every licence is allowed
# 3. clean build of both frameworks with warnings as errors
# 4. all tests on both frameworks

set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n== %s\n' "$1"; }

step "Tracked files"
build/check-tracked-files.sh

step "Third-party notices"
dotnet run build/notices.cs -- --check

step "Build"
dotnet build Minmini.slnx -c Release

step "Test"
dotnet test --solution Minmini.slnx -c Release --no-build

printf '\nGate passed.\n'

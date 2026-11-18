#!/usr/bin/env bash
# Packs the three packages and checks their shape, so it cannot drift from the decisions:
#
#   build/check-packages.sh
#
# - exactly Minmini, Minmini.Extensions.AI and Minmini.Cli, all at one prerelease version (ADR-006, decision 38)
# - each carries LICENSE, NOTICE, THIRD-PARTY-NOTICES.txt and README.md (ADR-001)
# - Minmini carries Core, Gguf, Tokenizer and Kernels for both frameworks and depends on nothing (decision 37)
# - Minmini.Extensions.AI depends on exactly Minmini and the two approved packages (decision 36)
# - no package depends on an unplanned Minmini.* package
# Nothing is published; the packages are written to a temporary folder and deleted.

set -euo pipefail
cd "$(dirname "$0")/.."

fail() { echo "error: $*" >&2; exit 1; }

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

version=$(dotnet msbuild src/Minmini.Core/Minmini.Core.csproj -getProperty:Version)
case "$version" in
    *-*) ;;
    *) fail "version $version is not a prerelease; packages stay prerelease until all five gates pass (ADR-006)." ;;
esac

for project in Minmini.Core Minmini.Extensions.AI Minmini.Cli; do
    dotnet pack "src/$project" -c Release -o "$out" --nologo -v quiet > /dev/null
done

(cd "$out" && ls *.nupkg | sort) > "$out/found.txt"
printf '%s\n' "Minmini.$version.nupkg" "Minmini.Cli.$version.nupkg" "Minmini.Extensions.AI.$version.nupkg" | sort > "$out/expected.txt"
diff -u "$out/expected.txt" "$out/found.txt" > /dev/null || fail "packages differ from the three planned ones: $(tr '\n' ' ' < "$out/found.txt")"

entries() { unzip -l "$1" | awk 'NR > 3 {print $4}'; }
dependencies() { unzip -p "$1" '*.nuspec' | grep -o '<dependency id="[^"]*"' | sed 's/.*id="//;s/"$//' | sort -u | tr '\n' ' '; }

for package in "$out"/*.nupkg; do
    name=$(basename "$package")
    for file in LICENSE NOTICE THIRD-PARTY-NOTICES.txt README.md; do
        entries "$package" | grep -qx "$file" || fail "$name does not contain $file."
    done
    if unzip -p "$package" '*.nuspec' | grep -Eq '<dependency id="Minmini\.(Core|Gguf|Tokenizer|Kernels)"'; then
        fail "$name depends on an unplanned Minmini package; those assemblies ship inside Minmini (decision 37)."
    fi
done

core="$out/Minmini.$version.nupkg"
for framework in net10.0 net11.0; do
    for assembly in Minmini.Core Minmini.Gguf Minmini.Tokenizer Minmini.Kernels; do
        entries "$core" | grep -qx "lib/$framework/$assembly.dll" || fail "Minmini lacks lib/$framework/$assembly.dll."
    done
done
[ -z "$(dependencies "$core")" ] || fail "Minmini must depend on nothing, but depends on: $(dependencies "$core")"

ai="$out/Minmini.Extensions.AI.$version.nupkg"
expected_ai="Microsoft.Extensions.AI.Abstractions Microsoft.Extensions.DependencyInjection.Abstractions Minmini "
[ "$(dependencies "$ai")" = "$expected_ai" ] || fail "Minmini.Extensions.AI depends on '$(dependencies "$ai")', expected '$expected_ai'."

entries "$out/Minmini.Cli.$version.nupkg" | grep -qx "tools/net10.0/any/minmini.dll" || fail "Minmini.Cli is not a .NET tool package."

echo "Packages: Minmini, Minmini.Extensions.AI and Minmini.Cli $version, shaped as planned."

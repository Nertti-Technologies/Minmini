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
# - each package holds exactly the planned files, so nothing extra ships by accident (P4-R3d)
# - dependencies are checked per target framework, not merged (P4-R3d)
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

entries() { unzip -l "$1" | awk 'NR > 3 && $4 != "" {print $4}'; }
dependencies() { unzip -p "$1" '*.nuspec' | grep -o '<dependency id="[^"]*"' | sed 's/.*id="//;s/"$//' | sort -u | tr '\n' ' '; }

# The dependency IDs of one target-framework group, sorted and space-separated.
group_dependencies() {
    unzip -p "$1" '*.nuspec' | awk -v tfm="$2" '
        /<group / { inside = index($0, "targetFramework=\"" tfm "\"") > 0 }
        /<\/group>/ { inside = 0 }
        inside && /<dependency / { match($0, /id="[^"]*"/); print substr($0, RSTART + 4, RLENGTH - 5) }' | sort | tr '\n' ' '
}

# The target frameworks of a package's dependency groups, sorted and space-separated.
group_frameworks() {
    unzip -p "$1" '*.nuspec' | grep -o '<group targetFramework="[^"]*"' | sed 's/.*="//;s/"$//' | sort | tr '\n' ' '
}

# Every file a package must hold, and nothing else: the legal files, NuGet's own metadata, and the listed payload.
expect_files() {
    local package=$1 nuspec=$2; shift 2
    {
        printf '%s\n' _rels/.rels "$nuspec" LICENSE NOTICE README.md THIRD-PARTY-NOTICES.txt '[Content_Types].xml'
        printf '%s\n' "$@"
    } | sort > "$out/expected-files.txt"
    entries "$package" | grep -v '^package/services/metadata/core-properties/[^/]*\.psmdcp$' | sort > "$out/found-files.txt"
    diff -u "$out/expected-files.txt" "$out/found-files.txt" > "$out/files.diff" \
        || fail "$(basename "$package") does not hold exactly the planned files:
$(grep '^[-+][^-+]' "$out/files.diff")"
}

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
# Exactly the two planned frameworks, so a third one cannot slip past the per-framework dependency checks (P4
# top-up review n3).
for library in "$core" "$out/Minmini.Extensions.AI.$version.nupkg"; do
    [ "$(group_frameworks "$library")" = "net10.0 net11.0 " ] || fail "$(basename "$library") has dependency groups for '$(group_frameworks "$library")', expected net10.0 and net11.0."
done
for framework in net10.0 net11.0; do
    for assembly in Minmini.Core Minmini.Gguf Minmini.Tokenizer Minmini.Kernels; do
        entries "$core" | grep -qx "lib/$framework/$assembly.dll" || fail "Minmini lacks lib/$framework/$assembly.dll."
    done
done
[ -z "$(dependencies "$core")" ] || fail "Minmini must depend on nothing, but depends on: $(dependencies "$core")"

ai="$out/Minmini.Extensions.AI.$version.nupkg"
# net11.0 has no DependencyInjection.Abstractions entry: the .NET 11 shared framework provides it, so NuGet prunes it.
expected_net10="Microsoft.Extensions.AI.Abstractions Microsoft.Extensions.DependencyInjection.Abstractions Minmini "
expected_net11="Microsoft.Extensions.AI.Abstractions Minmini "
[ "$(group_dependencies "$ai" net10.0)" = "$expected_net10" ] || fail "Minmini.Extensions.AI for net10.0 depends on '$(group_dependencies "$ai" net10.0)', expected '$expected_net10'."
[ "$(group_dependencies "$ai" net11.0)" = "$expected_net11" ] || fail "Minmini.Extensions.AI for net11.0 depends on '$(group_dependencies "$ai" net11.0)', expected '$expected_net11'."

cli="$out/Minmini.Cli.$version.nupkg"
unzip -p "$cli" '*.nuspec' | grep -q '<packageType name="DotnetTool"' || fail "Minmini.Cli is not a .NET tool package."

core_files=() ai_files=() cli_files=()
for framework in net10.0 net11.0; do
    for assembly in Minmini.Core Minmini.Gguf Minmini.Tokenizer Minmini.Kernels; do
        core_files+=("lib/$framework/$assembly.dll" "lib/$framework/$assembly.xml")
        cli_files+=("tools/$framework/any/$assembly.dll" "tools/$framework/any/$assembly.pdb" "tools/$framework/any/$assembly.xml")
    done
    ai_files+=("lib/$framework/Minmini.Extensions.AI.dll" "lib/$framework/Minmini.Extensions.AI.xml")
    for file in DotnetToolSettings.xml minmini.deps.json minmini.dll minmini.pdb minmini.runtimeconfig.json minmini.xml; do
        cli_files+=("tools/$framework/any/$file")
    done
done
expect_files "$core" Minmini.nuspec "${core_files[@]}"
expect_files "$ai" Minmini.Extensions.AI.nuspec "${ai_files[@]}"
expect_files "$cli" Minmini.Cli.nuspec "${cli_files[@]}"

echo "Packages: Minmini, Minmini.Extensions.AI and Minmini.Cli $version, shaped as planned."

using System.Reflection;
using Minmini.Testing;
using Xunit;

namespace Minmini.Core.Tests;

/// <summary>Proves that each boundary check can fail, so a passing boundary test is not vacuous.</summary>
public sealed class BoundaryCheckerTests
{
    private static readonly ProjectBoundary s_strict = new(
        "Minmini.Core",
        allowedProjects: ["Minmini.Gguf"],
        allowedPackages: [],
        allowsUnsafe: false);

    // A reference or package that came from an imported props file looks the same here as one in the
    // project file, which is the point of reading the restored graph.
    private const string Assets = """
        {
          "libraries": {
            "Minmini.Gguf/1.0.0": { "type": "project" },
            "Minmini.Kernels/1.0.0": { "type": "project" },
            "Some.Package/2.0.0": { "type": "package" },
            "Some.Transitive/1.0.0": { "type": "package" }
          },
          "project": {
            "restore": {
              "frameworks": {
                "net10.0": {
                  "projectReferences": {
                    "/repo/src/Minmini.Gguf/Minmini.Gguf.csproj": {},
                    "C:\\repo\\src\\Minmini.Kernels\\Minmini.Kernels.csproj": {}
                  }
                },
                "net11.0": {}
              }
            }
          }
        }
        """;

    [Fact]
    public void Restored_graph_reports_disallowed_project_and_every_package() =>
        Assert.Equal(
            [
                "Minmini.Core depends on package Some.Package, which ADR-002 does not allow.",
                "Minmini.Core depends on package Some.Transitive, which ADR-002 does not allow.",
                "Minmini.Core references project Minmini.Kernels, which ADR-002 does not allow.",
            ],
            s_strict.CheckRestoredGraph(Assets));

    [Fact]
    public void Unsafe_code_is_reported_outside_kernels() =>
        Assert.Single(s_strict.CheckUnsafeCode(Assembly.Load("Minmini.Kernels")));

    [Fact]
    public void Intrinsics_are_reported_outside_kernels() =>
        Assert.Single(s_strict.CheckSourceFiles(
        [
            ("Clean.cs", "namespace Minmini;"),
            ("Simd.cs", "using System.Runtime.Intrinsics.Arm;"),
        ]));
}

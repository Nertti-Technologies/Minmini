using System.Reflection;
using Minmini.Testing;
using Xunit;

namespace Minmini.Kernels.Tests;

public sealed class BoundaryTests
{
    // ADR-002: a project may depend only on those above it in the project table.
    private static readonly ProjectBoundary s_boundary = new(
        "Minmini.Kernels",
        allowedProjects: ["Minmini.Gguf", "Minmini.Tokenizer"],
        allowedPackages: [],
        allowsUnsafe: true);

    [Fact]
    public void Project_file_respects_ADR_002() =>
        Assert.Empty(s_boundary.CheckProjectFile());

    [Fact]
    public void Compiled_assembly_respects_ADR_002() =>
        Assert.Empty(s_boundary.CheckCompiledReferences(Assembly.Load("Minmini.Kernels")));
}

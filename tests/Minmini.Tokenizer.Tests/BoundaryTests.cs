using System.Reflection;
using Minmini.Testing;
using Xunit;

namespace Minmini.Tokenizer.Tests;

public sealed class BoundaryTests
{
    // ADR-002: a project may depend only on those above it in the project table.
    private static readonly ProjectBoundary s_boundary = new(
        "Minmini.Tokenizer",
        allowedProjects: ["Minmini.Gguf"],
        allowedPackages: [],
        allowsUnsafe: false);

    [Fact]
    public void Restored_dependencies_respect_ADR_002() =>
        Assert.Empty(s_boundary.CheckRestoredGraph());

    [Fact]
    public void Compiled_assembly_respects_ADR_002() =>
        Assert.Empty(s_boundary.CheckCompiledReferences(Assembly.Load("Minmini.Tokenizer")));

    [Fact]
    public void Unsafe_code_respects_ADR_002() =>
        Assert.Empty(s_boundary.CheckUnsafeCode(Assembly.Load("Minmini.Tokenizer")));

    [Fact]
    public void Source_files_respect_ADR_002() =>
        Assert.Empty(s_boundary.CheckSourceFiles());
}

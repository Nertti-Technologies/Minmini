using System.Reflection;
using Xunit;

namespace Minmini.Extensions.AI.Tests;

/// <summary>
/// Decisions 39-41: the public types of the two library packages, pinned. Everything else in the five assemblies is
/// internal, so a type cannot become public API, and a compatibility promise, without changing this list and the
/// documentation with it. This project references all five assemblies, so the check lives here.
/// </summary>
public sealed class PublicApiTests
{
    private static readonly string[] s_assemblies = ["Minmini.Gguf", "Minmini.Tokenizer", "Minmini.Kernels", "Minmini.Core", "Minmini.Extensions.AI"];

    private static readonly string[] s_public =
    [
        // Minmini package: loading and generating.
        "Minmini.ChatTurn",
        "Minmini.ChatTurnRole",
        "Minmini.GeneratedToken",
        "Minmini.GenerationOptions",
        "Minmini.ModelDownloadProgress",
        "Minmini.ModelInfo",
        "Minmini.ModelOptions",
        "Minmini.ModelSource",
        "Minmini.SamplingOptions",
        "Minmini.TernaryModel",

        // Minmini package: errors.
        "Minmini.DownloadErrorCodes",
        "Minmini.DownloadException",
        "Minmini.GenerationErrorCodes",
        "Minmini.GenerationException",
        "Minmini.MinminiException",
        "Minmini.ModelFileErrorCodes",
        "Minmini.ModelFileException",
        "Minmini.TokenizerErrorCodes",
        "Minmini.TokenizerException",

        // Minmini package: the model's tokenizer, through TernaryModel.Tokenizer.
        "Minmini.Tokenizer.ITokenizer",
        "Minmini.Tokenizer.TokenStreamDecoder",

        // Minmini.Extensions.AI package.
        "Minmini.MinminiExtensions",
    ];

    [Fact]
    public void The_public_types_are_exactly_the_documented_ones()
    {
        string[] exported =
        [
            .. from name in s_assemblies
               from type in Assembly.Load(name).GetExportedTypes()
               select type.FullName,
        ];
        Assert.Equal(s_public.Order(StringComparer.Ordinal), exported.Order(StringComparer.Ordinal));
    }

    [Fact]
    public void The_kernels_assembly_has_no_public_types() =>
        Assert.Empty(Assembly.Load("Minmini.Kernels").GetExportedTypes());
}

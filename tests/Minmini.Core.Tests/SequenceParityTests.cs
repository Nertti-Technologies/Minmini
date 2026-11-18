using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Testing;
using Xunit;

namespace Minmini.Core.Tests;

/// <summary>
/// P2-T06: comparisons 2 and 3 of ADR-005 on the real golden data. Skipped, visibly, without it; a skip is not a pass
/// at a gate. Comparison 1 (SIMD against scalar) needs SIMD kernels and is P3-T04.
/// </summary>
public sealed class SequenceParityTests
{
    // Both comparisons use one generation run over every prompt (minutes with the scalar kernel), so it runs once.
    private static readonly Lazy<IReadOnlyList<PromptParity>?> s_results = new(() =>
        GoldenFixtures.FromEnvironment() is { } fixtures ? SequenceParity.Run(fixtures, CancellationToken.None) : null);

    private static IReadOnlyList<PromptParity> Results()
    {
        IReadOnlyList<PromptParity>? results = s_results.Value;
        if (results is null)
        {
            Assert.Skip($"Golden data not present: set {GoldenFixtures.EnvironmentVariable} (runbook P0-T07). A skip is not a pass at a gate.");
        }

        TestContext.Current.TestOutputHelper?.WriteLine(SequenceParity.Report(results));
        return results;
    }

    [Fact]
    public void Comparison_2_greedy_tokens_and_logits_match_the_reference()
    {
        IReadOnlyList<PromptParity> results = Results();

        // Only the prompt whose text contains special-token markup lacks reference logits, by design (runbook P0-T07).
        Assert.All(results.Where(r => r.ReferenceLogits is null), r => Assert.Equal("p10-special-as-text", r.Id));
        IReadOnlyList<string> failures = SequenceParity.ReferenceFailures(results);
        Assert.True(failures.Count == 0, $"Comparison 2 fails for {string.Join(", ", failures)}:\n{SequenceParity.Report(results)}");
    }

    [Fact]
    public void Comparison_3_logits_agree_with_the_full_precision_reference()
    {
        IReadOnlyList<PromptParity> results = Results();
        if (results.All(r => r.FullPrecisionLogits is null))
        {
            Assert.Skip("The capture has no full-precision data (runbook P0-T07 step 8). A skip is not a pass at a gate.");
        }

        IReadOnlyList<string> failures = SequenceParity.FullPrecisionFailures(results);
        Assert.True(failures.Count == 0, $"Comparison 3 fails for {string.Join(", ", failures)}:\n{SequenceParity.Report(results)}");
    }
}

/// <summary>The comparison logic on a synthetic capture made from the tiny model, so it is tested on every CI run.</summary>
public sealed class SequenceParityHarnessTests : IDisposable
{
    private const int Generated = 6;
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"minmini-fixtures-{Guid.NewGuid():N}");

    public void Dispose() => Directory.Delete(_root, recursive: true);

    // Writes a capture whose reference is our own greedy output, after `alter` changes the token list.
    private GoldenFixtures Write(Func<int[], int[]>? alter = null, string? stopType = "limit", Func<float[], float[]>? alterFullPrecision = null)
    {
        Directory.CreateDirectory(Path.Combine(_root, "models"));
        byte[] model = GgufBuilder.TinyBitNet().Build();
        string modelPath = Path.Combine(_root, "models", GoldenFixtures.ModelFileName);
        File.WriteAllBytes(modelPath, model);
        BitNetWeights weights;
        using (IModelFile file = ModelFile.Open(modelPath))
        {
            weights = BitNetWeights.Load(file, TestContext.Current.CancellationToken);
        }

        string[] ids = ["p01-short", "p02-longer"];
        int[][] prompts = [[1, 5], [3, 1, 4, 1, 5]];
        for (int i = 0; i < ids.Length; i++)
        {
            var pass = new ForwardPass(weights, new ScalarTernaryKernel());
            var sampler = new Sampler(SamplingOptions.Greedy);
            float[] logits = [];
            foreach (int token in prompts[i])
            {
                logits = pass.Next(token).ToArray();
            }

            float[] promptLogits = logits;
            int[] greedy = new int[Generated];
            for (int g = 0; g < Generated; g++)
            {
                greedy[g] = sampler.Sample(logits, []);
                logits = pass.Next(greedy[g]).ToArray();
            }

            string folder = Path.Combine(_root, "reference", ids[i]);
            Directory.CreateDirectory(folder);
            File.WriteAllText(Path.Combine(folder, "tokens.json"), JsonSerializer.Serialize(prompts[i]));
            File.WriteAllBytes(Path.Combine(folder, "logits.f32"), Bytes(promptLogits));
            File.WriteAllText(Path.Combine(folder, "greedy.json"), JsonSerializer.Serialize(new { tokens = (alter ?? (t => t))(greedy), stop_type = stopType }));
            File.WriteAllBytes(Path.Combine(folder, "fp_logits.f32"), Bytes((alterFullPrecision ?? (l => l))(promptLogits)));
            File.WriteAllText(Path.Combine(folder, "fp_greedy.json"), JsonSerializer.Serialize(new { tokens = greedy }));
        }

        File.WriteAllText(Path.Combine(_root, "reference", "manifest.json"), JsonSerializer.Serialize(new
        {
            model = new { sha256 = Convert.ToHexStringLower(SHA256.HashData(model)) },
            prompts = ids,
        }));
        return new GoldenFixtures(_root);
    }

    private static byte[] Bytes(float[] values)
    {
        byte[] raw = new byte[values.Length * 4];
        for (int v = 0; v < values.Length; v++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(v * 4), values[v]);
        }

        return raw;
    }

    private static IReadOnlyList<PromptParity> Run(GoldenFixtures fixtures) => SequenceParity.Run(fixtures, TestContext.Current.CancellationToken);

    [Fact]
    public void Our_own_output_as_reference_passes_both_comparisons()
    {
        IReadOnlyList<PromptParity> results = Run(Write());
        Assert.Empty(SequenceParity.ReferenceFailures(results));
        Assert.Empty(SequenceParity.FullPrecisionFailures(results));
        Assert.All(results, r => Assert.Equal(1.0, r.ReferenceLogits!.Value.Cosine, 1e-12));
        Assert.Contains("p02-longer: 5 prompt tokens; reference 6 tokens, identical", SequenceParity.Report(results), StringComparison.Ordinal);
    }

    [Fact]
    public void A_later_token_difference_is_found_at_its_position()
    {
        IReadOnlyList<PromptParity> results = Run(Write(t => [.. t[..4], (t[4] + 1) % 8, t[5]]));
        Assert.All(results, r => Assert.Equal(4, r.ReferenceDivergence));
        Assert.Equal(["p01-short", "p02-longer"], SequenceParity.ReferenceFailures(results));
    }

    [Fact]
    public void A_reference_that_stopped_at_an_end_token_requires_ours_to_stop_there()
    {
        // The tiny model's end token is 1. Claim the reference stopped after 3 tokens; ours must then produce 1.
        IReadOnlyList<PromptParity> results = Run(Write(t => t[..3], stopType: "eos"));
        foreach (PromptParity r in results)
        {
            GoldenPrompt prompt = new GoldenFixtures(_root).Load(r.Id);
            Assert.Equal(3, prompt.GreedyTokens.Length);
        }

        IReadOnlyList<string> failures = SequenceParity.ReferenceFailures(results);
        Assert.All(results, r => Assert.True(r.ReferenceDivergence is null or 3));
        Assert.Equal(results.Where(r => r.ReferenceDivergence == 3).Select(r => r.Id), failures);
    }

    [Fact]
    public void Full_precision_logits_outside_tolerance_fail_comparison_3_only()
    {
        var random = new Random(3);
        IReadOnlyList<PromptParity> results = Run(Write(alterFullPrecision: l => [.. l.Select(_ => (float)random.NextDouble())]));
        Assert.Empty(SequenceParity.ReferenceFailures(results));
        Assert.Equal(["p01-short", "p02-longer"], SequenceParity.FullPrecisionFailures(results));
    }

    [Fact]
    public void Full_precision_token_differences_are_reported_not_failed()
    {
        string fp = Path.Combine(_root, "reference", "p01-short", "fp_greedy.json");
        GoldenFixtures fixtures = Write();
        File.WriteAllText(fp, """{"tokens":[7,7,7]}""");
        IReadOnlyList<PromptParity> results = Run(fixtures);
        Assert.NotNull(results[0].FullPrecisionDivergence);
        Assert.Empty(SequenceParity.FullPrecisionFailures(results));
        Assert.Contains("full precision differs at", SequenceParity.Report(results), StringComparison.Ordinal);
    }

    [Fact]
    public void Logits_of_the_wrong_length_are_refused()
    {
        GoldenFixtures fixtures = Write();
        File.WriteAllBytes(Path.Combine(_root, "reference", "p01-short", "logits.f32"), new byte[12]);
        Assert.Throws<InvalidDataException>(() => Run(fixtures));
    }
}

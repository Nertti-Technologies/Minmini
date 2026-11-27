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
    private GoldenFixtures Write(Func<int[], int[]>? alter = null, string? stopType = "limit", Func<float[], float[]>? alterFullPrecision = null, uint? endOfSequence = null, int promptCount = 2, float[]? margins = null)
    {
        Directory.CreateDirectory(Path.Combine(_root, "models"));
        GgufBuilder builder = GgufBuilder.TinyBitNet();
        if (endOfSequence is { } eos)
        {
            // Metadata only: the weights, and so the generated tokens, stay the same.
            builder = builder.Without("tokenizer.ggml.eos_token_id").AddUInt32("tokenizer.ggml.eos_token_id", eos);
        }

        byte[] model = builder.Build();
        string modelPath = Path.Combine(_root, "models", GoldenFixtures.ModelFileName);
        File.WriteAllBytes(modelPath, model);
        BitNetWeights weights;
        using (IModelFile file = ModelFile.Open(modelPath))
        {
            weights = BitNetWeights.Load(file, TestContext.Current.CancellationToken);
        }

        string[] ids = new[] { "p01-short", "p02-longer" }[..promptCount];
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
            File.WriteAllText(Path.Combine(folder, "greedy.json"), JsonSerializer.Serialize(new { tokens = (alter ?? (t => t))(greedy), stop_type = stopType, top2_margins = margins }));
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

    private static float[] Floats(byte[] raw)
    {
        float[] values = new float[raw.Length / 4];
        for (int v = 0; v < values.Length; v++)
        {
            values[v] = BinaryPrimitives.ReadSingleLittleEndian(raw.AsSpan(v * 4));
        }

        return values;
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

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_reference_that_stopped_at_an_end_token_requires_ours_to_stop_there(bool oursStops)
    {
        // Our 4th greedy token, from a first capture of our own output.
        int fourth = Write(promptCount: 1).Load("p01-short").GreedyTokens[3];
        Directory.Delete(_root, recursive: true);

        // The reference stopped after 3 tokens at an end token; the file's end token is our 4th token or another.
        uint eos = (uint)(oursStops ? fourth : (fourth + 1) % 8);
        IReadOnlyList<PromptParity> results = Run(Write(t => t[..3], stopType: "eos", endOfSequence: eos, promptCount: 1));
        Assert.Equal(oursStops ? null : 3, results[0].ReferenceDivergence);
        Assert.Equal(oursStops ? [] : ["p01-short"], SequenceParity.ReferenceFailures(results));
    }

    [Fact]
    public void A_capture_without_a_stop_reason_is_refused() =>
        Assert.Throws<InvalidDataException>(() => Run(Write(stopType: null)));

    [Fact]
    public void Full_precision_logits_missing_for_one_prompt_fail_comparison_3()
    {
        GoldenFixtures fixtures = Write();
        File.Delete(Path.Combine(_root, "reference", "p02-longer", "fp_logits.f32"));
        Assert.Equal(["p02-longer"], SequenceParity.FullPrecisionFailures(Run(fixtures)));
    }

    // Margins for the six generated steps: decisive everywhere except step 4, which gets `atFour`.
    private static float[] MarginsWithStepFour(float atFour) => [2f, 2f, 2f, 2f, atFour, 2f];

    [Fact]
    public void A_divergence_at_a_reference_near_tie_is_reported_not_failed()
    {
        IReadOnlyList<PromptParity> results = Run(Write(t => [.. t[..4], (t[4] + 1) % 8, t[5]], margins: MarginsWithStepFour(0.3f)));
        Assert.All(results, r => Assert.Equal(4, r.ReferenceDivergence));
        Assert.Empty(SequenceParity.ReferenceFailures(results));
        Assert.Contains("differs at 4 (reference top-two margin 0.3000, near-tie)", SequenceParity.Report(results), StringComparison.Ordinal);
    }

    [Fact]
    public void A_divergence_where_the_reference_margin_reaches_the_limit_fails()
    {
        // The limit itself is not a near-tie: only margins below it excuse a divergence.
        float limit = (float)ParityTolerances.NearTieMargin;
        IReadOnlyList<PromptParity> results = Run(Write(t => [.. t[..4], (t[4] + 1) % 8, t[5]], margins: MarginsWithStepFour(limit)));
        Assert.Equal(["p01-short", "p02-longer"], SequenceParity.ReferenceFailures(results));
    }

    [Fact]
    public void Margins_that_do_not_match_the_decided_steps_are_refused()
    {
        Assert.Throws<InvalidDataException>(() => Run(Write(margins: [0.1f, 0.2f])));
        Directory.Delete(_root, recursive: true);
        Assert.Throws<InvalidDataException>(() => Run(Write(margins: MarginsWithStepFour(-1f))));
    }

    [Fact]
    public void Full_precision_far_from_both_engines_passes_comparison_3()
    {
        // The reference is our own output here, so it is exactly as far from the full-precision logits as we are.
        var random = new Random(3);
        IReadOnlyList<PromptParity> results = Run(Write(alterFullPrecision: l => [.. l.Select(_ => (float)random.NextDouble())]));
        Assert.Empty(SequenceParity.ReferenceFailures(results));
        Assert.Empty(SequenceParity.FullPrecisionFailures(results));
    }

    [Fact]
    public void Ours_further_from_full_precision_than_the_reference_fails_comparison_3()
    {
        GoldenFixtures fixtures = Write();
        string folder = Path.Combine(_root, "reference", "p01-short");
        byte[] ours = File.ReadAllBytes(Path.Combine(folder, "logits.f32"));
        var random = new Random(5);
        byte[] other = new byte[ours.Length];
        for (int i = 0; i < other.Length; i += 4)
        {
            BinaryPrimitives.WriteSingleLittleEndian(other.AsSpan(i), (float)random.NextDouble());
        }

        // Reference and full precision agree exactly (r = 1); ours is unrelated to both.
        File.WriteAllBytes(Path.Combine(folder, "logits.f32"), other);
        File.WriteAllBytes(Path.Combine(folder, "fp_logits.f32"), other);
        Assert.Equal(["p01-short"], SequenceParity.FullPrecisionFailures(Run(fixtures)));
    }

    [Theory]
    [InlineData(0.03, false)]
    [InlineData(0.07, true)]
    public void Comparison_3_allows_our_r_slightly_below_the_reference_only(double belowReference, bool fails)
    {
        GoldenFixtures fixtures = Write(promptCount: 1);
        string folder = Path.Combine(_root, "reference", "p01-short");
        double[] ours = [.. Floats(File.ReadAllBytes(Path.Combine(folder, "logits.f32"))).Select(v => (double)v)];

        // s: a fixed pattern, centred and made exactly uncorrelated with our logits, so that for fp = ours + k s
        // r(ours, fp) = sd(ours) / sqrt(var(ours) + k^2 var(s)). Solve for k at r = 1 - belowReference.
        double meanOurs = ours.Average();
        double[] centred = [.. ours.Select(v => v - meanOurs)];
        double[] s = [.. Enumerable.Range(0, ours.Length).Select(i => Math.Sin(i * 2.399))];
        double meanS = s.Average();
        s = [.. s.Select(v => v - meanS)];
        double projection = s.Zip(centred, (a, b) => a * b).Sum() / centred.Sum(v => v * v);
        s = [.. s.Zip(centred, (a, b) => a - projection * b)];
        double r = 1 - belowReference;
        double k = Math.Sqrt(centred.Sum(v => v * v) * (1 / (r * r) - 1) / s.Sum(v => v * v));
        float[] fullPrecision = [.. ours.Zip(s, (o, n) => (float)(o + k * n))];

        // The reference equals full precision (r = 1), so ours is allowed down to r = 0.95.
        File.WriteAllBytes(Path.Combine(folder, "logits.f32"), Bytes(fullPrecision));
        File.WriteAllBytes(Path.Combine(folder, "fp_logits.f32"), Bytes(fullPrecision));
        PromptParity result = Run(fixtures)[0];
        Assert.Equal(r, result.FullPrecisionLogits!.Value.Pearson, 1e-4);
        Assert.Equal(fails ? ["p01-short"] : [], SequenceParity.FullPrecisionFailures([result]));
    }

    [Fact]
    public void Constant_logits_fail_comparison_3_rather_than_pass_on_NaN()
    {
        // A constant set has no variance, so r is NaN; a NaN must fail, not slip past a comparison.
        GoldenFixtures fixtures = Write(promptCount: 1);
        string folder = Path.Combine(_root, "reference", "p01-short");
        int n = File.ReadAllBytes(Path.Combine(folder, "logits.f32")).Length / 4;
        File.WriteAllBytes(Path.Combine(folder, "fp_logits.f32"), Bytes(new float[n]));
        Assert.Equal(["p01-short"], SequenceParity.FullPrecisionFailures(Run(fixtures)));
    }

    [Fact]
    public void Non_finite_fixture_logits_are_refused()
    {
        GoldenFixtures fixtures = Write(promptCount: 1);
        string path = Path.Combine(_root, "reference", "p01-short", "fp_logits.f32");
        byte[] raw = File.ReadAllBytes(path);
        BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(4), float.NaN);
        File.WriteAllBytes(path, raw);
        Assert.Throws<InvalidDataException>(() => Run(fixtures));
    }

    [Theory]
    [InlineData("0.5")]
    [InlineData("\"x\"")]
    [InlineData("[0.1, \"x\", 0.1, 0.1, 0.1, 0.1]")]
    public void Malformed_margins_are_refused(string margins)
    {
        GoldenFixtures fixtures = Write(promptCount: 1);
        string path = Path.Combine(_root, "reference", "p01-short", "greedy.json");
        string json = File.ReadAllText(path).Replace("\"top2_margins\":null", $"\"top2_margins\":{margins}", StringComparison.Ordinal);
        Assert.Contains(margins, json, StringComparison.Ordinal);
        File.WriteAllText(path, json);
        Assert.Throws<InvalidDataException>(() => Run(fixtures));
    }

    [Theory]
    [InlineData(4, true)]
    [InlineData(3, false)]
    public void An_end_token_stop_needs_a_margin_for_the_end_step_too(int margins, bool accepted)
    {
        // Our 4th greedy token, from a first capture of our own output, becomes the file's end token.
        int fourth = Write(promptCount: 1).Load("p01-short").GreedyTokens[3];
        Directory.Delete(_root, recursive: true);

        // The reference made 3 tokens, then the end token: 4 decided steps, so 4 margins; the end step is a near-tie.
        float[] list = [.. Enumerable.Repeat(2f, margins - 1), 0.1f];
        GoldenFixtures fixtures = Write(t => t[..3], stopType: "eos", endOfSequence: (uint)((fourth + 1) % 8), promptCount: 1, margins: list);
        if (!accepted)
        {
            Assert.Throws<InvalidDataException>(() => Run(fixtures));
            return;
        }

        // Ours does not stop where the reference did, but the reference's end step was a near-tie: excused.
        IReadOnlyList<PromptParity> results = Run(fixtures);
        Assert.Equal(3, results[0].ReferenceDivergence);
        Assert.Empty(SequenceParity.ReferenceFailures(results));
    }

    [Fact]
    public void Reference_logits_missing_fail_comparison_3()
    {
        GoldenFixtures fixtures = Write();
        File.Delete(Path.Combine(_root, "reference", "p02-longer", "logits.f32"));
        Assert.Equal(["p02-longer"], SequenceParity.FullPrecisionFailures(Run(fixtures)));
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

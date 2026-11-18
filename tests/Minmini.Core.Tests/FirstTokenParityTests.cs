using System.Security.Cryptography;
using System.Text;
using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Testing;
using Xunit;

namespace Minmini.Core.Tests;

/// <summary>
/// P1-T05, the Phase 1 exit criterion: for fixed input token IDs, the scalar forward pass picks the same first output
/// token as the reference. Logit differences are reported, not asserted; ADR-005 sets their tolerance in Phase 2.
/// </summary>
public sealed class FirstTokenParityTests
{
    [Fact]
    public void First_token_matches_the_reference_for_every_prompt()
    {
        GoldenFixtures? fixtures = GoldenFixtures.FromEnvironment();
        if (fixtures is null)
        {
            Assert.Skip($"Golden data not present: set {GoldenFixtures.EnvironmentVariable} (runbook P0-T07). A skip is not a pass at a gate.");
        }

        (string report, IReadOnlyList<string> mismatches) = Compare(fixtures);
        TestContext.Current.TestOutputHelper?.WriteLine(report);
        Assert.True(mismatches.Count == 0, $"First token differs for {string.Join(", ", mismatches)}:\n{report}");
    }

    /// <summary>Runs every prompt and returns a report line per prompt, and the prompts whose first token differs.</summary>
    internal static (string Report, IReadOnlyList<string> Mismatches) Compare(GoldenFixtures fixtures)
    {
        string actualSha256 = Sha256(fixtures.ModelPath);
        if (!string.Equals(actualSha256, fixtures.ExpectedModelSha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException($"The model's SHA-256 is {actualSha256}; the capture was made with {fixtures.ExpectedModelSha256}.");
        }
        BitNetWeights weights;
        using (IModelFile model = ModelFile.Open(fixtures.ModelPath))
        {
            weights = BitNetWeights.Load(model);
        }

        var report = new StringBuilder();
        var mismatches = new List<string>();
        foreach (string id in fixtures.PromptIds)
        {
            GoldenPrompt prompt = fixtures.Load(id);
            var pass = new ForwardPass(weights, new ScalarTernaryKernel());
            float[] logits = [];
            foreach (int token in prompt.Tokens)
            {
                logits = pass.Next(token).ToArray();
            }

            int ours = ArgMax(logits);
            int reference = prompt.GreedyTokens[0];
            report.Append(System.Globalization.CultureInfo.InvariantCulture, $"{id}: {prompt.Tokens.Length} tokens, ours {ours}, reference {reference}");
            if (prompt.Logits is { } golden)
            {
                Assert.Equal(golden.Length, logits.Length);
                report.Append(System.Globalization.CultureInfo.InvariantCulture, $", reference logits argmax {ArgMax(golden)}, max |diff| {MaxAbsDiff(logits, golden):G4}, cosine {Cosine(logits, golden):F6}");
            }

            report.AppendLine();
            if (ours != reference)
            {
                mismatches.Add(id);
            }
        }

        return (report.ToString(), mismatches);
    }

    private static string Sha256(string path)
    {
        using FileStream stream = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }

    internal static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best])
            {
                best = i;
            }
        }

        return best;
    }

    private static double MaxAbsDiff(float[] a, float[] b) => a.Zip(b, (x, y) => Math.Abs((double)x - y)).Max();

    private static double Cosine(float[] a, float[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }

        return dot / Math.Sqrt(na * nb);
    }
}

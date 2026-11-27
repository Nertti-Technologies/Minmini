using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Testing;

namespace Minmini.Core.Tests;

/// <summary>
/// The tolerances for comparisons 2 and 3 (ADR-005, decision 54, 27 Nov 2026). Measured on the pinned reference's golden
/// data (10 prompts, 320 greedy steps); each margin above a measured worst case is an <b>estimate</b>.
/// </summary>
internal static class ParityTolerances
{
    /// <summary>Comparison 2: a greedy divergence fails unless the reference's own top-two logit margin at that step
    /// is below this. Source: the reference's batched and incremental decodes differ in that margin by 0.4131 at the
    /// 99th percentile (0.9519 at most) and pick different tokens at 6 of 320 steps; 0.5 is an estimate above that.</summary>
    public const double NearTieMargin = 0.5;

    /// <summary>Comparison 2, minimum cosine between our last-prompt logits and the reference's. Worst measured
    /// 0.9642 (p08, a flat distribution); 0.95 is an estimate below it.</summary>
    public const double ReferenceCosine = 0.95;

    /// <summary>Comparison 2, largest allowed absolute difference of one logit. Worst measured 1.809 at the last
    /// prompt position, 2.319 at any position; 2.5 is an estimate above it.</summary>
    public const double ReferenceMaxAbsDiff = 2.5;

    /// <summary>Comparison 3: our Pearson r with the full-precision logits may be at most this much below the
    /// reference's. Largest measured gap 0.037 (p08); 0.05 is an estimate above it.</summary>
    public const double FullPrecisionPearsonGap = 0.05;
}

/// <summary>How one set of logits compares with another.</summary>
internal readonly record struct LogitAgreement(double MaxAbsDiff, double Cosine, double Pearson, bool SameArgMax);

/// <summary>One prompt's results. A divergence index is the first generated position that differs, or null.</summary>
internal sealed record PromptParity(
    string Id,
    int PromptTokens,
    int ReferenceTokens,
    int? ReferenceDivergence,
    double? ReferenceMarginAtDivergence,
    LogitAgreement? ReferenceLogits,
    int? FullPrecisionDivergence,
    LogitAgreement? FullPrecisionLogits,
    double? ReferencePearsonWithFullPrecision);

/// <summary>
/// Comparisons 2 and 3 of ADR-005 over the golden data: greedy generation from the reference's prompt tokens with the
/// scalar kernel, compared token by token with the reference, and our last-prompt logits compared with the
/// reference's and the full-precision capture's.
/// </summary>
internal static class SequenceParity
{
    public static IReadOnlyList<PromptParity> Run(GoldenFixtures fixtures, CancellationToken cancellationToken)
    {
        string sha256;
        using (FileStream stream = File.OpenRead(fixtures.ModelPath))
        {
            sha256 = Convert.ToHexStringLower(SHA256.HashData(stream));
        }

        if (!string.Equals(sha256, fixtures.ExpectedModelSha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException($"The model's SHA-256 is {sha256}; the capture was made with {fixtures.ExpectedModelSha256}.");
        }

        BitNetWeights weights;
        HashSet<int> endTokens;
        using (IModelFile model = ModelFile.Open(fixtures.ModelPath))
        {
            weights = BitNetWeights.Load(model, cancellationToken);
            endTokens = EndTokens(model.Tokenizer);
        }

        var results = new List<PromptParity>();
        foreach (string id in fixtures.PromptIds)
        {
            GoldenPrompt prompt = fixtures.Load(id);
            if (prompt.StopType is null)
            {
                // Without it the end-token check would be skipped silently.
                throw new InvalidDataException($"{id}/greedy.json does not say why the reference stopped (stop_type).");
            }

            // One more than the reference produced when it stopped at an end token, so that stop is checked too.
            int needed = Math.Max(prompt.GreedyTokens.Length + (prompt.StopType == "eos" ? 1 : 0), prompt.FullPrecisionGreedy?.Length ?? 0);
            (float[] logits, int[] ours) = Generate(weights, prompt.Tokens, needed, cancellationToken);

            int? referenceDivergence = FirstDivergence(ours, prompt.GreedyTokens);
            if (referenceDivergence is null && prompt.StopType == "eos" && !endTokens.Contains(ours[prompt.GreedyTokens.Length]))
            {
                referenceDivergence = prompt.GreedyTokens.Length;
            }

            results.Add(new PromptParity(
                id,
                prompt.Tokens.Length,
                prompt.GreedyTokens.Length,
                referenceDivergence,
                referenceDivergence is { } at && prompt.ReferenceMargins is { } margins ? margins[at] : null,
                prompt.Logits is { } reference ? Agreement(logits, reference) : null,
                prompt.FullPrecisionGreedy is { } fp ? FirstDivergence(ours, fp) : null,
                prompt.FullPrecisionLogits is { } fpLogits ? Agreement(logits, fpLogits) : null,
                prompt.Logits is { } r && prompt.FullPrecisionLogits is { } f ? Agreement(r, f).Pearson : null));
        }

        return results;
    }

    /// <summary>
    /// Comparison 2 failures: a token difference, unless the reference's own top-two margin at that step is a near-tie
    /// (a capture without margins excuses nothing), and logits outside tolerance.
    /// </summary>
    public static IReadOnlyList<string> ReferenceFailures(IEnumerable<PromptParity> results) =>
    [
        .. from r in results
           let logits = r.ReferenceLogits
           // Each check is written as the condition that must hold, so a NaN (constant or non-finite logits) fails.
           where r.ReferenceDivergence is not null && !(r.ReferenceMarginAtDivergence < ParityTolerances.NearTieMargin)
               || logits is { } l && !(l.SameArgMax && l.Cosine >= ParityTolerances.ReferenceCosine && l.MaxAbsDiff <= ParityTolerances.ReferenceMaxAbsDiff)
           select r.Id,
    ];

    /// <summary>
    /// Comparison 3 failures: our Pearson r with the full-precision logits more than the allowed gap below the
    /// reference's, or not judgeable (full-precision logits missing for a prompt when the capture has them for others,
    /// or reference logits missing). Argmax and token sequences are reported, not failed: the full-precision run is an
    /// independent implementation, and the reference itself disagrees with it on some prompts (decision 54).
    /// </summary>
    public static IReadOnlyList<string> FullPrecisionFailures(IReadOnlyList<PromptParity> results)
    {
        bool captured = results.Any(r => r.FullPrecisionLogits is not null);
        return
        [
            .. from r in results
               where r.FullPrecisionLogits is { } l
                   ? r.ReferencePearsonWithFullPrecision is not { } referencePearson || !(l.Pearson >= referencePearson - ParityTolerances.FullPrecisionPearsonGap)
                   : captured
               select r.Id,
        ];
    }

    public static string Report(IEnumerable<PromptParity> results)
    {
        var report = new StringBuilder();
        foreach (PromptParity r in results)
        {
            report.Append(CultureInfo.InvariantCulture, $"{r.Id}: {r.PromptTokens} prompt tokens; reference {r.ReferenceTokens} tokens, ");
            report.Append(r.ReferenceDivergence is { } d ? $"differs at {d}" : "identical");
            if (r.ReferenceMarginAtDivergence is { } margin)
            {
                report.Append(CultureInfo.InvariantCulture, $" (reference top-two margin {margin:F4}{(margin < ParityTolerances.NearTieMargin ? ", near-tie" : string.Empty)})");
            }

            Append(report, "reference logits", r.ReferenceLogits);
            if (r.FullPrecisionDivergence is { } fd)
            {
                report.Append(CultureInfo.InvariantCulture, $"; full precision differs at {fd}");
            }

            Append(report, "full-precision logits", r.FullPrecisionLogits);
            if (r.ReferencePearsonWithFullPrecision is { } rp)
            {
                report.Append(CultureInfo.InvariantCulture, $"; reference-to-full-precision r {rp:F4}");
            }

            report.AppendLine();
        }

        return report.ToString();
    }

    private static void Append(StringBuilder report, string label, LogitAgreement? agreement)
    {
        if (agreement is { } a)
        {
            report.Append(CultureInfo.InvariantCulture, $"; {label} max |diff| {a.MaxAbsDiff:G4}, cosine {a.Cosine:F6}, r {a.Pearson:F4}, {(a.SameArgMax ? "same" : "different")} argmax");
        }
    }

    // Our greedy decoding: the logits after the prompt, and `count` tokens chosen with ties to the lower ID.
    private static (float[] Logits, int[] Tokens) Generate(BitNetWeights weights, int[] prompt, int count, CancellationToken cancellationToken)
    {
        var pass = new ForwardPass(weights, new ScalarTernaryKernel());
        var sampler = new Sampler(SamplingOptions.Greedy);
        float[] logits = [];
        foreach (int token in prompt)
        {
            logits = pass.Next(token).ToArray();
        }

        float[] promptLogits = logits;
        int[] tokens = new int[count];
        for (int i = 0; i < count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            tokens[i] = sampler.Sample(logits, []);
            if (i + 1 < count)
            {
                logits = pass.Next(tokens[i]).ToArray();
            }
        }

        return (promptLogits, tokens);
    }

    private static int? FirstDivergence(int[] ours, int[] theirs)
    {
        for (int i = 0; i < theirs.Length; i++)
        {
            if (i >= ours.Length || ours[i] != theirs[i])
            {
                return i;
            }
        }

        return null;
    }

    // The tokens at which the reference ends generation: the file's end-of-sequence token and the end-of-turn tokens.
    private static HashSet<int> EndTokens(TokenizerMetadata tokenizer)
    {
        var end = new HashSet<int> { tokenizer.EndOfSequenceId };
        for (int i = 0; i < tokenizer.Tokens.Count; i++)
        {
            if (tokenizer.TokenTypes[i] == TokenType.Control && tokenizer.Tokens[i] is "<|eot_id|>" or "<|eom_id|>")
            {
                end.Add(i);
            }
        }

        return end;
    }

    private static LogitAgreement Agreement(float[] ours, float[] theirs)
    {
        if (ours.Length != theirs.Length)
        {
            throw new InvalidDataException($"The capture has {theirs.Length} logits; the model has {ours.Length}.");
        }

        double dot = 0, na = 0, nb = 0, maxDiff = 0, sumA = 0, sumB = 0;
        for (int i = 0; i < ours.Length; i++)
        {
            dot += (double)ours[i] * theirs[i];
            na += (double)ours[i] * ours[i];
            nb += (double)theirs[i] * theirs[i];
            sumA += ours[i];
            sumB += theirs[i];
            maxDiff = Math.Max(maxDiff, Math.Abs((double)ours[i] - theirs[i]));
        }

        // Pearson r: the cosine of the mean-centred vectors, so a constant offset between two logit sets is ignored.
        double meanA = sumA / ours.Length, meanB = sumB / ours.Length, cov = 0, va = 0, vb = 0;
        for (int i = 0; i < ours.Length; i++)
        {
            double a = ours[i] - meanA, b = theirs[i] - meanB;
            cov += a * b;
            va += a * a;
            vb += b * b;
        }

        return new LogitAgreement(maxDiff, dot / Math.Sqrt(na * nb), cov / Math.Sqrt(va * vb), FirstTokenParityTests.ArgMax(ours) == FirstTokenParityTests.ArgMax(theirs));
    }
}

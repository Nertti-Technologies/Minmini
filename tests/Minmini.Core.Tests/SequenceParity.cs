using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Testing;

namespace Minmini.Core.Tests;

/// <summary>
/// The tolerances for comparisons 2 and 3 (ADR-005). Every value here is an <b>estimate</b> until the P0-T07 capture
/// is measured; before the Phase 2 gate each is replaced by a value derived from that measurement, with its source.
/// </summary>
internal static class ParityTolerances
{
    /// <summary>Comparison 2, minimum cosine between our last-prompt logits and the reference's. Estimate.</summary>
    public const double ReferenceCosine = 0.999;

    /// <summary>Comparison 2, largest allowed absolute difference of one logit. Estimate.</summary>
    public const double ReferenceMaxAbsDiff = 0.5;

    /// <summary>Comparison 3, minimum cosine against the full-precision logits. Estimate.</summary>
    public const double FullPrecisionCosine = 0.99;
}

/// <summary>How one set of our logits compares with another.</summary>
internal readonly record struct LogitAgreement(double MaxAbsDiff, double Cosine, bool SameArgMax);

/// <summary>One prompt's results. A divergence index is the first generated position that differs, or null.</summary>
internal sealed record PromptParity(
    string Id,
    int PromptTokens,
    int ReferenceTokens,
    int? ReferenceDivergence,
    LogitAgreement? ReferenceLogits,
    int? FullPrecisionDivergence,
    LogitAgreement? FullPrecisionLogits);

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
                prompt.Logits is { } reference ? Agreement(logits, reference) : null,
                prompt.FullPrecisionGreedy is { } fp ? FirstDivergence(ours, fp) : null,
                prompt.FullPrecisionLogits is { } fpLogits ? Agreement(logits, fpLogits) : null));
        }

        return results;
    }

    /// <summary>Comparison 2 failures: any token difference, and logits outside tolerance.</summary>
    public static IReadOnlyList<string> ReferenceFailures(IEnumerable<PromptParity> results) =>
    [
        .. from r in results
           let logits = r.ReferenceLogits
           where r.ReferenceDivergence is not null
               || logits is { } l && (!l.SameArgMax || l.Cosine < ParityTolerances.ReferenceCosine || l.MaxAbsDiff > ParityTolerances.ReferenceMaxAbsDiff)
           select r.Id,
    ];

    /// <summary>
    /// Comparison 3 failures: logits outside tolerance, or missing for a prompt when the capture has them for others.
    /// Token sequences are reported, not required to match: the full-precision run is an independent implementation
    /// whose float rounding can turn a near-tie (runbook P0-T07).
    /// </summary>
    public static IReadOnlyList<string> FullPrecisionFailures(IReadOnlyList<PromptParity> results)
    {
        bool captured = results.Any(r => r.FullPrecisionLogits is not null);
        return
        [
            .. from r in results
               where r.FullPrecisionLogits is { } l ? l.Cosine < ParityTolerances.FullPrecisionCosine : captured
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
            Append(report, "reference logits", r.ReferenceLogits);
            if (r.FullPrecisionDivergence is { } fd)
            {
                report.Append(CultureInfo.InvariantCulture, $"; full precision differs at {fd}");
            }

            Append(report, "full-precision logits", r.FullPrecisionLogits);
            report.AppendLine();
        }

        return report.ToString();
    }

    private static void Append(StringBuilder report, string label, LogitAgreement? agreement)
    {
        if (agreement is { } a)
        {
            report.Append(CultureInfo.InvariantCulture, $"; {label} max |diff| {a.MaxAbsDiff:G4}, cosine {a.Cosine:F6}, {(a.SameArgMax ? "same" : "different")} argmax");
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

        double dot = 0, na = 0, nb = 0, maxDiff = 0;
        for (int i = 0; i < ours.Length; i++)
        {
            dot += (double)ours[i] * theirs[i];
            na += (double)ours[i] * ours[i];
            nb += (double)theirs[i] * theirs[i];
            maxDiff = Math.Max(maxDiff, Math.Abs((double)ours[i] - theirs[i]));
        }

        return new LogitAgreement(maxDiff, dot / Math.Sqrt(na * nb), FirstTokenParityTests.ArgMax(ours) == FirstTokenParityTests.ArgMax(theirs));
    }
}

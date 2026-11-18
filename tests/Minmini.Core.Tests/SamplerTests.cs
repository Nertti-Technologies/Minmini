using Xunit;

namespace Minmini.Core.Tests;

public sealed class SamplerTests
{
    private static float[] LogProbabilities(params double[] p) => [.. p.Select(v => (float)Math.Log(v))];

    private static double[] Frequencies(SamplingOptions options, float[] logits, int draws = 20_000)
    {
        var sampler = new Sampler(options);
        double[] counts = new double[logits.Length];
        for (int i = 0; i < draws; i++)
        {
            counts[sampler.Sample(logits, [])]++;
        }

        return [.. counts.Select(c => c / draws)];
    }

    [Fact]
    public void SplitMix64_matches_the_published_sequence_for_seed_0()
    {
        var random = new SplitMix64(0);
        Assert.Equal([0xE220A8397B1DCDAFUL, 0x6E789E6AA1B965F4UL, 0x06C45D188009454FUL], new[] { random.Next(), random.Next(), random.Next() });
    }

    [Fact]
    public void Greedy_picks_the_highest_logit_and_the_lower_id_on_ties()
    {
        var sampler = new Sampler(SamplingOptions.Greedy);
        Assert.Equal(2, sampler.Sample([1f, 3f, 5f, 4f], []));
        Assert.Equal(1, sampler.Sample([1f, 5f, 5f, 4f], []));
    }

    [Fact]
    public void Sampling_follows_the_softmax_at_temperature_1()
    {
        double[] f = Frequencies(new SamplingOptions { Temperature = 1f, TopK = 0, TopP = 1f, Seed = 7 }, LogProbabilities(0.5, 0.3, 0.2));

        // 20,000 draws: one standard deviation is at most 0.0035, so 0.02 is more than 5.
        Assert.Equal(0.5, f[0], 0.02);
        Assert.Equal(0.3, f[1], 0.02);
        Assert.Equal(0.2, f[2], 0.02);
    }

    [Fact]
    public void Temperature_sharpens_the_distribution()
    {
        // At temperature 0.5 the weights become 0.25 : 0.09 : 0.04, so 0.658 : 0.237 : 0.105.
        double[] f = Frequencies(new SamplingOptions { Temperature = 0.5f, TopK = 0, TopP = 1f, Seed = 7 }, LogProbabilities(0.5, 0.3, 0.2));
        Assert.Equal(0.658, f[0], 0.02);
        Assert.Equal(0.105, f[2], 0.02);
    }

    [Fact]
    public void Top_k_keeps_only_the_k_most_likely()
    {
        double[] f = Frequencies(new SamplingOptions { Temperature = 1f, TopK = 2, TopP = 1f, Seed = 3 }, LogProbabilities(0.5, 0.2, 0.3));
        Assert.Equal(0, f[1]);
        Assert.Equal(0.625, f[0], 0.02);
    }

    [Fact]
    public void Top_p_keeps_the_shortest_run_reaching_p()
    {
        // 0.5 + 0.3 reaches 0.75; 0.2 is cut.
        double[] f = Frequencies(new SamplingOptions { Temperature = 1f, TopK = 0, TopP = 0.75f, Seed = 3 }, LogProbabilities(0.5, 0.3, 0.2));
        Assert.Equal(0, f[2]);
        Assert.Equal(0.625, f[0], 0.02);
    }

    [Fact]
    public void Top_k_1_and_tiny_top_p_are_greedy()
    {
        float[] logits = [0.1f, 2f, 1.9f, -3f];
        Assert.Equal(1, Frequencies(new SamplingOptions { TopK = 1, Seed = 1 }, logits, 500)[1]);
        Assert.Equal(1, Frequencies(new SamplingOptions { TopK = 0, TopP = 1e-6f, Seed = 1 }, logits, 500)[1]);
    }

    [Fact]
    public void The_same_seed_gives_the_same_tokens()
    {
        float[] logits = [.. Enumerable.Range(0, 1000).Select(i => MathF.Sin(i))];
        int[] Draw(ulong seed)
        {
            var s = new Sampler(new SamplingOptions { Seed = seed, TopK = 0 });
            return [.. Enumerable.Range(0, 50).Select(_ => s.Sample(logits, []))];
        }

        Assert.Equal(Draw(42), Draw(42));
        Assert.NotEqual(Draw(42), Draw(43));
    }

    [Fact]
    public void Top_k_draws_only_from_the_k_best_by_score_then_id()
    {
        var random = new Random(5);
        float[] logits = [.. Enumerable.Range(0, 5000).Select(_ => (float)Math.Round(random.NextDouble() * 20, 1))];
        var a = new Sampler(new SamplingOptions { Seed = 9, TopK = 50, TopP = 1f });

        // With top-k 50 every draw is among the 50 best, ties broken by lower ID.
        int[] best = [.. Enumerable.Range(0, logits.Length).OrderByDescending(i => logits[i]).ThenBy(i => i).Take(50)];
        for (int i = 0; i < 2000; i++)
        {
            Assert.Contains(a.Sample(logits, []), best);
        }
    }

    [Fact]
    public void Repetition_penalty_divides_positive_and_multiplies_negative_logits_once_per_token()
    {
        // Token 0 (logit 2) repeated twice in the window becomes 1, below token 1 (1.5); token 2 (-1) becomes -2.
        var sampler = new Sampler(SamplingOptions.Greedy with { RepetitionPenalty = 2f });
        Assert.Equal(1, sampler.Sample([2f, 1.5f, -1f], [0, 0, 2]));

        // Outside the window it has no effect.
        var windowed = new Sampler(SamplingOptions.Greedy with { RepetitionPenalty = 2f, RepetitionWindow = 1 });
        Assert.Equal(0, windowed.Sample([2f, 1.5f, -1f], [0, 2]));
    }

    [Fact]
    public void History_ids_outside_the_vocabulary_are_rejected() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new Sampler(SamplingOptions.Greedy with { RepetitionPenalty = 1.1f }).Sample([1f, 2f], [5]));

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public void Non_finite_logits_are_mn4003(float bad) =>
        Assert.Equal(GenerationErrorCodes.NonFiniteLogits, Assert.Throws<GenerationException>(() => new Sampler(SamplingOptions.Greedy).Sample([1f, bad], [])).Code);

    public static TheoryData<SamplingOptions> BadOptions() =>
    [
        new SamplingOptions { Temperature = -0.1f },
        new SamplingOptions { Temperature = float.NaN },
        new SamplingOptions { TopK = -1 },
        new SamplingOptions { TopP = 0f },
        new SamplingOptions { TopP = 1.01f },
        new SamplingOptions { RepetitionPenalty = 0f },
        new SamplingOptions { RepetitionPenalty = float.PositiveInfinity },
        new SamplingOptions { RepetitionWindow = -1 },
    ];

    [Theory]
    [MemberData(nameof(BadOptions))]
    public void Out_of_range_options_are_mn4001(SamplingOptions options) =>
        Assert.Equal(GenerationErrorCodes.InvalidOptions, Assert.Throws<GenerationException>(() => new Sampler(options)).Code);

    public static TheoryData<SamplingOptions> EveryPath() =>
    [
        SamplingOptions.Greedy,
        new SamplingOptions { Seed = 3 },
        new SamplingOptions { Seed = 3, TopK = 0 },
        new SamplingOptions { Seed = 3, TopK = 5, TopP = 0.5f, RepetitionPenalty = 1.3f, RepetitionWindow = 4 },
    ];

    // P3-T07 / P2-R3e: after the first call has sized its buffers, sampling allocates nothing per token.
    [Theory]
    [MemberData(nameof(EveryPath))]
    public void Steady_state_sampling_allocates_nothing(SamplingOptions options)
    {
        float[] logits = [.. Enumerable.Range(0, 300).Select(i => MathF.Sin(i * 0.37f) * 4f)];
        int[] history = [1, 5, 9, 5, 200];
        var sampler = new Sampler(options);
        sampler.Sample(logits, history);

        // A batch that allocates nothing proves no per-token cost; a one-time runtime cost (seen once in about 15
        // full test runs under load) can spoil one batch only.
        Assert.Equal(0, WarmUp.QuietestBatch(() => sampler.Sample(logits, history)));
    }

    // The reused heap and comparers must give the same draws as fresh ones.
    [Theory]
    [MemberData(nameof(EveryPath))]
    public void A_reused_sampler_draws_like_a_fresh_one(SamplingOptions options)
    {
        float[][] steps = [.. Enumerable.Range(0, 12).Select(s => Enumerable.Range(0, 300).Select(i => MathF.Cos((i + s) * 0.21f) * 3f).ToArray())];
        var reused = new Sampler(options);
        int[] once = [.. steps.Select(l => reused.Sample(l, [2, 4]))];
        int[] fresh = [.. steps.Select((l, i) =>
        {
            var s = new Sampler(options);
            for (int j = 0; j < i; j++)
            {
                s.Sample(steps[j], [2, 4]);
            }

            return s.Sample(l, [2, 4]);
        })];
        Assert.Equal(fresh, once);
    }

    // P3-R1 m3: the test above compares the new code with itself. These draws come from the sampler as it was before
    // P3-T07 reused its buffers (commit 1553c68^, captured 19 Nov 2026 with the same steps), so a reuse bug that
    // changes the draws fails here.
    public static TheoryData<int, int[]> DrawsBeforeReuse() => new()
    {
        { 0, [0, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19] },
        { 1, [299, 267, 59, 296, 146, 293, 263, 234, 292, 232, 111, 110] },
        { 2, [239, 181, 60, 266, 236, 262, 203, 266, 140, 107, 172, 201] },
        { 3, [0, 298, 58, 27, 26, 55, 24, 292, 52, 290, 289, 288] },
    };

    [Theory]
    [MemberData(nameof(DrawsBeforeReuse))]
    public void A_reused_sampler_draws_as_the_sampler_did_before_reuse(int path, int[] expected)
    {
        SamplingOptions options = EveryPath().ElementAt(path).Data;
        float[][] steps = [.. Enumerable.Range(0, 12).Select(s => Enumerable.Range(0, 300).Select(i => MathF.Cos((i + s) * 0.21f) * 3f).ToArray())];
        var sampler = new Sampler(options);
        Assert.Equal(expected, steps.Select(l => sampler.Sample(l, [2, 4])));
    }

    [Fact]
    public void Logits_are_not_modified()
    {
        float[] logits = [2f, 1.5f, -1f];
        new Sampler(new SamplingOptions { RepetitionPenalty = 2f, Seed = 1 }).Sample(logits, [0, 2]);
        Assert.Equal([2f, 1.5f, -1f], logits);
    }
}

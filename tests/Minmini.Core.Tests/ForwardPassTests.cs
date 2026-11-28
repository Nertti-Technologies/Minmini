using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Testing;
using Xunit;

namespace Minmini.Core.Tests;

public sealed class ForwardPassTests
{
    private static BitNetWeights Load(GgufBuilder builder)
    {
        string path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, builder.Build());
        try
        {
            using IModelFile model = ModelFile.Open(path);
            return BitNetWeights.Load(model);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static readonly BitNetWeights s_tiny = Load(GgufBuilder.TinyBitNet(blocks: 2));

    private static float[][] Run(BitNetWeights weights, params int[] tokens)
    {
        var pass = new ForwardPass(weights, new ScalarTernaryKernel());
        return [.. tokens.Select(t => pass.Next(t).ToArray())];
    }

    [Fact]
    public void Produces_finite_logits_for_every_token()
    {
        float[][] logits = Run(s_tiny, 1, 5, 2, 7);
        Assert.All(logits, l => Assert.Equal(8, l.Length));
        Assert.All(logits.SelectMany(l => l), v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void Is_deterministic() =>
        Assert.Equal(Run(s_tiny, 3, 1, 4), Run(s_tiny, 3, 1, 4));

    [Fact]
    public void Earlier_tokens_change_later_logits() =>
        Assert.NotEqual(Run(s_tiny, 1, 4)[1], Run(s_tiny, 2, 4)[1]);

    /// <summary>
    /// Compares with the independent double-precision implementation over 20 seeded models of 16 tokens each.
    /// Per-value tolerances do not work here: int8 requantization flips cascade, and the correct code's worst single
    /// position differs by 0.46 of the logit range. Aggregates separate correct code from wiring errors (measured
    /// 18 Nov 2026, P1 code review m6): correct code has mean cosine 0.9967 and a different top token at 13 of 320
    /// positions (4.1%); the closest planted error, a missing attention scale, has 0.9788 and 37 (11.6%); a wrong
    /// head grouping, rotary pairing or position, a missing sub-norm and an unsquared ReLU all have 0.85 or less and
    /// 126 or more.
    /// </summary>
    [Fact]
    public void Matches_an_independent_double_precision_reference()
    {
        double cosineSum = 0;
        int positions = 0, differentTop = 0;
        for (int seed = 1; seed <= 20; seed++)
        {
            BitNetWeights weights = Load(GgufBuilder.TinyBitNet(blocks: 2, seed: seed));
            var random = new Random(seed * 7);
            int[] tokens = [.. Enumerable.Range(0, 16).Select(_ => random.Next(8))];
            float[][] actual = Run(weights, tokens);
            double[][] expected = NaiveReference.Run(weights, tokens);
            for (int t = 0; t < tokens.Length; t++)
            {
                cosineSum += Cosine(actual[t], expected[t]);
                positions++;
                if (ArgMax(actual[t]) != ArgMax(expected[t]))
                {
                    differentTop++;
                }
            }
        }

        double meanCosine = cosineSum / positions;
        Assert.True(meanCosine >= 0.99, $"mean cosine {meanCosine:F5}");
        Assert.True(differentTop <= positions * 0.08, $"different top token at {differentTop} of {positions} positions");
    }

    [Fact]
    public void Cache_growth_does_not_change_results()
    {
        BitNetWeights weights = Load(GgufBuilder.TinyBitNet(contextLength: 40));
        int[] tokens = [.. Enumerable.Range(0, 40).Select(i => (i * 5) % 8)];
        var growing = new ForwardPass(weights, new ScalarTernaryKernel(), initialCapacity: 1);
        var fixedSize = new ForwardPass(weights, new ScalarTernaryKernel(), initialCapacity: 40);
        foreach (int token in tokens)
        {
            Assert.Equal(fixedSize.Next(token).ToArray(), growing.Next(token).ToArray());
        }
    }

    // P2-T03: a rewound pass continues exactly as a fresh pass over the kept prefix.
    [Fact]
    public void Rewinding_reuses_the_prefix()
    {
        var reused = new ForwardPass(s_tiny, new ScalarTernaryKernel());
        foreach (int token in (int[])[3, 1, 4, 1, 5])
        {
            reused.Next(token);
        }

        reused.Rewind(2);
        Assert.Equal(2, reused.Position);
        float[][] fresh = Run(s_tiny, 3, 1, 7, 2);
        Assert.Equal(fresh[2], reused.Next(7).ToArray());
        Assert.Equal(fresh[3], reused.Next(2).ToArray());
    }

    [Fact]
    public void Cache_memory_follows_the_tokens_processed()
    {
        BitNetWeights weights = Load(GgufBuilder.TinyBitNet(contextLength: 1024));
        var pass = new ForwardPass(weights, new ScalarTernaryKernel());
        pass.Next(1);
        long small = pass.CacheBytes;
        for (int i = 1; i < 300; i++)
        {
            pass.Next(i % 8);
        }

        // 2 blocks x keys and values x positions x 64 values x 2 bytes.
        Assert.Equal(2L * 2 * 256 * 64 * 2, small);
        Assert.Equal(2L * 2 * 512 * 64 * 2, pass.CacheBytes);
    }

    [Fact]
    public void A_shorter_context_can_be_chosen()
    {
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel(), contextLength: 3);
        for (int i = 0; i < 3; i++)
        {
            pass.Next(i);
        }

        Assert.Throws<InvalidOperationException>(() => pass.Next(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ForwardPass(s_tiny, new ScalarTernaryKernel(), contextLength: 17));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ForwardPass(s_tiny, new ScalarTernaryKernel(), contextLength: 0));
    }

    // Weights are checked to be finite at load; values too large for float arithmetic are caught at the logits.
    [Fact]
    public void Logits_that_overflow_are_an_error_not_a_nan()
    {
        byte[] huge = new byte[128 * 4];
        for (int i = 0; i < 128; i++)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(huge.AsSpan(i * 4), 3e38f);
        }

        BitNetWeights weights = Load(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Data = huge }));
        var pass = new ForwardPass(weights, new ScalarTernaryKernel());
        Assert.Equal(GenerationErrorCodes.NonFiniteLogits, Assert.Throws<GenerationException>(() => pass.Next(1)).Code);
    }

    // P3-T07 / P2-R3e: prompt positions before the last skip the output head; the cache, and so every later logit,
    // must be exactly what Next would have left.
    [Fact]
    public void Advancing_without_logits_leaves_the_same_state_as_next()
    {
        int[] tokens = [1, 7, 3, 6, 5, 2];
        float[][] reference = Run(s_tiny, tokens);
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel());
        for (int i = 0; i < tokens.Length - 1; i++)
        {
            pass.Advance(tokens[i]);
        }

        Assert.Equal(tokens.Length - 1, pass.Position);
        Assert.Equal(reference[^1], pass.Next(tokens[^1]).ToArray());
    }

    [Fact]
    public void A_failed_advance_leaves_the_cache_unchanged()
    {
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel(), contextLength: 2);
        pass.Advance(1);
        Assert.Throws<ArgumentOutOfRangeException>(() => pass.Advance(-1));
        Assert.Equal(1, pass.Position);
    }

    // P3-T07: once the cache has room, processing a token allocates nothing.
    [Fact]
    public void Steady_state_tokens_allocate_nothing()
    {
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel(), initialCapacity: 16);
        pass.Next(1);
        pass.Advance(2);

        // Each step runs two tokens and rewinds them, so the cache never grows; immune to one-time runtime costs.
        int step = 0;
        Assert.Equal(0, WarmUp.QuietestBatch(() =>
        {
            pass.Advance(step % 8);
            pass.Next(7 - (step++ % 8));
            pass.Rewind(2);
        }));
    }

    // P3-T05: the thread count changes only the speed. Every row is split (minimum 1 row per chunk), so the tiny
    // model's products really run on several threads.
    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(8)]
    public void Logits_are_bit_identical_on_any_number_of_threads(int threads)
    {
        int[] tokens = [1, 5, 2, 7, 0, 3, 3, 6];
        float[][] single = Run(s_tiny, tokens);
        using var workers = new RowWorkers(threads, minimumRows: 1);
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel(), workers: workers);
        for (int i = 0; i < tokens.Length; i++)
        {
            float[] logits = pass.Next(tokens[i]).ToArray();
            Assert.Equal(single[i].Select(BitConverter.SingleToInt32Bits), logits.Select(BitConverter.SingleToInt32Bits));
        }
    }

    [Fact]
    public void Steady_state_tokens_on_several_threads_allocate_nothing_on_the_generation_thread()
    {
        using var workers = new RowWorkers(4, minimumRows: 1);
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel(), initialCapacity: 16, workers: workers);
        pass.Next(1);
        pass.Advance(2);
        WarmUp.WaitOnce(workers);

        // Within the 16-position cache: rewound each step, so no step ever grows it.
        Assert.Equal(0, WarmUp.QuietestBatch(() =>
        {
            pass.Rewind(2);
            pass.Advance(3);
            pass.Next(4);
        }));
    }

    // PB security review N-2: two different sequences at once on one set of workers, with attention split into
    // one-row chunks, each give exactly their single-threaded logits; per-thread scratch never mixes them. Odd repeats
    // advance the first 8 tokens as one batch, so the per-token steps also run split across the workers for both
    // sequences at once (PB top-up security review I-2).
    [Fact]
    public void Concurrent_sequences_sharing_workers_do_not_mix()
    {
        int[][] prompts = [[1, 5, 2, 7, 0, 3, 3, 6, 4, 2, 1, 7], [6, 0, 4, 4, 1, 2, 5, 7, 3, 0, 6, 1]];
        float[][][] single = [.. prompts.Select(p => Run(s_tiny, p))];
        using var workers = new RowWorkers(4, minimumRows: 1);
        var failures = new System.Collections.Concurrent.ConcurrentQueue<Exception>();
        Thread[] callers =
        [
            .. prompts.Select((prompt, which) => new Thread(() =>
            {
                try
                {
                    for (int repeat = 0; repeat < 20; repeat++)
                    {
                        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel(), workers: workers);
                        int first = repeat % 2 == 1 ? 8 : 0;
                        if (first > 0)
                        {
                            pass.Advance(prompt.AsSpan(0, first), CancellationToken.None);
                        }

                        for (int i = first; i < prompt.Length; i++)
                        {
                            float[] logits = pass.Next(prompt[i]).ToArray();
                            Assert.Equal(single[which][i].Select(BitConverter.SingleToInt32Bits), logits.Select(BitConverter.SingleToInt32Bits));
                        }
                    }
                }
#pragma warning disable CA1031 // Collected and asserted on the test thread.
                catch (Exception ex)
#pragma warning restore CA1031
                {
                    failures.Enqueue(ex);
                }
            })),
        ];

        Array.ForEach(callers, c => c.Start());
        Array.ForEach(callers, c => c.Join());
        Assert.Empty(failures);
    }

    // PB review M1: a sequence that grows, without rewinding, allocates nothing once its cache is sized. Run on a new
    // thread, whose per-thread attention scratch starts empty, so earlier tests on the test thread cannot have grown it
    // already (PB top-up review m1): scratch sized to the length, not the cache, would allocate at every new position.
    [Fact]
    public void A_growing_sequence_allocates_nothing_within_its_cache()
    {
        long allocated = -1;
        Exception? failure = null;
        var thread = new Thread(() =>
        {
            try
            {
                var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel(), initialCapacity: 16);
                pass.Next(1);
                long before = GC.GetAllocatedBytesForCurrentThread();
                for (int token = 0; token < 12; token++)
                {
                    pass.Next(token % 8);
                }

                allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            }
#pragma warning disable CA1031 // Carried to the test thread and rethrown there.
            catch (Exception ex)
#pragma warning restore CA1031
            {
                failure = ex;
            }
        });
        thread.Start();
        thread.Join();
        Assert.Null(failure);
        Assert.Equal(0, allocated);
    }

    // Decision 52: a prompt advanced in batches leaves exactly the state of advancing it one token at a time; checked
    // by the logits of the last prompt token and of three tokens after it, bit for bit, on the scalar kernel and on
    // this CPU's kernel, on one and on several threads. 37 prompt tokens leave partial batches at every size.
    private static readonly BitNetWeights s_longer = Load(GgufBuilder.TinyBitNet(blocks: 2, contextLength: 64));

    public static TheoryData<int, string, int> BatchCases()
    {
        var cases = new TheoryData<int, string, int>();
        foreach (int batch in new[] { 1, 2, 3, 5, ForwardPass.MaxBatch })
        {
            foreach (string kernel in new[] { "scalar", KernelSelector.Select().Name }.Distinct())
            {
                foreach (int threads in new[] { 1, 3 })
                {
                    cases.Add(batch, kernel, threads);
                }
            }
        }

        return cases;
    }

    [Theory]
    [MemberData(nameof(BatchCases))]
    public void Batched_prompts_leave_exactly_the_state_of_single_tokens(int batch, string kernelName, int threads)
    {
        ITernaryKernel kernel = KernelSelector.Candidates.Single(c => c.Name == kernelName).Create();
        int[] prompt = [.. Enumerable.Range(0, 37).Select(i => (i * 5 + 3) % 8)];
        int[] after = [4, 0, 6];

        var single = new ForwardPass(s_longer, kernel);
        foreach (int token in prompt[..^1])
        {
            single.Advance(token);
        }

        int[][] expected = [.. new[] { prompt[^1] }.Concat(after).Select(t => single.Next(t).ToArray().Select(BitConverter.SingleToInt32Bits).ToArray())];

        using var workers = new RowWorkers(threads, minimumRows: 1);
        var batched = new ForwardPass(s_longer, kernel, workers: workers);
        for (int start = 0; start < prompt.Length - 1; start += batch)
        {
            batched.Advance(prompt.AsSpan(start, Math.Min(batch, prompt.Length - 1 - start)), TestContext.Current.CancellationToken);
        }

        Assert.Equal(prompt.Length - 1, batched.Position);
        int[][] actual = [.. new[] { prompt[^1] }.Concat(after).Select(t => batched.Next(t).ToArray().Select(BitConverter.SingleToInt32Bits).ToArray())];
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void A_failed_batch_leaves_the_cache_unchanged()
    {
        var pass = new ForwardPass(s_longer, new ScalarTernaryKernel(), contextLength: 6);
        pass.Advance([1, 2], TestContext.Current.CancellationToken);
        var fresh = new ForwardPass(s_longer, new ScalarTernaryKernel());
        fresh.Advance([1, 2], TestContext.Current.CancellationToken);
        float[] reference = fresh.Next(3).ToArray();

        // A bad token anywhere in the batch, a batch past the context, an empty or oversized batch.
        Assert.Throws<ArgumentOutOfRangeException>(() => pass.Advance([3, 8], TestContext.Current.CancellationToken));
        Assert.Throws<InvalidOperationException>(() => pass.Advance([3, 4, 5, 6, 7], TestContext.Current.CancellationToken));
        Assert.Throws<ArgumentOutOfRangeException>(() => pass.Advance([], TestContext.Current.CancellationToken));
        Assert.Throws<ArgumentOutOfRangeException>(() => pass.Advance(new int[ForwardPass.MaxBatch + 1], TestContext.Current.CancellationToken));
        Assert.Equal(2, pass.Position);
        Assert.Equal(reference, pass.Next(3).ToArray());
    }

    // Review minor 2: a batch that fails after earlier blocks have written its reserved positions still leaves the cache
    // as it was; the next token's logits match a pass that never saw the batch, bit for bit.
    private sealed class FailingKernel(int failOnCall) : ITernaryKernel
    {
        private readonly ScalarTernaryKernel _inner = new();
        private int _calls;

        public string Name => "failing";

        public void MultiplyRows(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, Span<int> output) =>
            _inner.MultiplyRows(packedRows, activations, output);

        public void MultiplyRowsBatch(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, int tokens, Span<int> output)
        {
            if (++_calls == failOnCall)
            {
                throw new InvalidOperationException("injected");
            }

            _inner.MultiplyRowsBatch(packedRows, activations, tokens, output);
        }
    }

    [Fact]
    public void A_batch_failing_part_way_leaves_the_cache_unchanged()
    {
        // Seven batch products per block on one thread: call 10 fails in the second block, after the first wrote keys
        // and values for every reserved position.
        var pass = new ForwardPass(s_longer, new FailingKernel(failOnCall: 10));
        pass.Advance(1);
        Assert.Throws<InvalidOperationException>(() => pass.Advance([3, 4, 5], TestContext.Current.CancellationToken));
        Assert.Equal(1, pass.Position);

        var fresh = new ForwardPass(s_longer, new ScalarTernaryKernel());
        fresh.Advance(1);
        Assert.Equal(fresh.Next(6).ToArray().Select(BitConverter.SingleToInt32Bits), pass.Next(6).ToArray().Select(BitConverter.SingleToInt32Bits));
    }

    // Cancellation is checked before each block of a batch: a cancelled batch stops and leaves the cache as it was.
    [Fact]
    public void A_cancelled_batch_leaves_the_cache_unchanged()
    {
        var pass = new ForwardPass(s_longer, new ScalarTernaryKernel());
        pass.Advance([1, 2], TestContext.Current.CancellationToken);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Assert.Throws<OperationCanceledException>(() => pass.Advance([3, 4, 5], cancelled.Token));
        Assert.Equal(2, pass.Position);

        var fresh = new ForwardPass(s_longer, new ScalarTernaryKernel());
        fresh.Advance([1, 2], TestContext.Current.CancellationToken);
        Assert.Equal(fresh.Next(6).ToArray(), pass.Next(6).ToArray());
    }

    [Fact]
    public void Steady_state_batches_allocate_nothing()
    {
        var pass = new ForwardPass(s_longer, new ScalarTernaryKernel(), initialCapacity: 64);
        int[] batch = [.. Enumerable.Range(0, ForwardPass.MaxBatch).Select(i => i % 8)];
        pass.Advance(batch, TestContext.Current.CancellationToken);
        pass.Rewind(0);
        Assert.Equal(0, WarmUp.QuietestBatch(() =>
        {
            pass.Advance(batch, CancellationToken.None);
            pass.Next(3);
            pass.Rewind(0);
        }));
    }

    private static int ArgMax(IReadOnlyList<float> values) => values.Select((v, i) => (v, i)).MaxBy(p => p.v).i;

    private static int ArgMax(IReadOnlyList<double> values) => values.Select((v, i) => (v, i)).MaxBy(p => p.v).i;

    private static double Cosine(float[] a, double[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += b[i] * b[i];
        }

        return dot / Math.Sqrt(na * nb);
    }

    [Fact]
    public void Rejects_a_token_outside_the_vocabulary()
    {
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel());
        Assert.Throws<ArgumentOutOfRangeException>(() => pass.Next(8));
        Assert.Throws<ArgumentOutOfRangeException>(() => pass.Next(-1));
    }

    [Fact]
    public void Stops_at_the_context_length()
    {
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel());
        for (int i = 0; i < 16; i++)
        {
            pass.Next(i % 8);
        }

        Assert.Throws<InvalidOperationException>(() => pass.Next(0));
    }

    [Fact]
    public void Invalid_ternary_code_fails_at_load()
    {
        byte[] bad = new byte[(128 * 128 / 4) + 32];
        bad[0] = 0b11_00_00_00;
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(bad.AsSpan(128 * 128 / 4), 1f);
        ModelFileException ex = Assert.Throws<ModelFileException>(() => Load(GgufBuilder.TinyBitNet().WithTensor("blk.1.attn_q.weight", t => t with { Data = bad })));
        Assert.Equal(ModelFileErrorCodes.TensorData, ex.Code);
    }
}

using System.Security.Cryptography;
using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Testing;
using Minmini.Tokenizer;
using Xunit;

namespace Minmini.Core.Tests;

public sealed class TernaryModelTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
    private readonly ModelManifest _manifest;
    private readonly long _length;

    public TernaryModelTests()
    {
        byte[] bytes = GgufBuilder.TinyChatModel().Build();
        File.WriteAllBytes(_path, bytes);
        _manifest = new ModelManifest([new("Tiny test model", Convert.ToHexStringLower(SHA256.HashData(bytes)), PreTokenizer.Llama3, ChatFormat.BitNetB158, bytes.Length)]);
        _length = bytes.Length;
    }

    public void Dispose() => File.Delete(_path);

    private Task<TernaryModel> Load(ModelOptions? options = null, CancellationToken cancellationToken = default) =>
        TernaryModel.LoadAsync(_path, options, _manifest, cancellationToken);

    private static readonly ChatTurn[] s_hello = [new(ChatTurnRole.User, "Hi")];

    private static async Task<List<GeneratedToken>> Collect(IAsyncEnumerable<GeneratedToken> stream)
    {
        var tokens = new List<GeneratedToken>();
        await foreach (GeneratedToken token in stream)
        {
            tokens.Add(token);
        }

        return tokens;
    }

    private static GenerationOptions Greedy(int maxTokens) => new() { Sampling = SamplingOptions.Greedy, MaxTokens = maxTokens };

    [Fact]
    public async Task Loads_and_describes_the_model()
    {
        using TernaryModel model = await Load(new ModelOptions { ContextTokens = 32 }, TestContext.Current.CancellationToken);
        Assert.Equal(new ModelInfo("Tiny test model", Minmini.Kernels.KernelSelector.Select().Name, 32, 259, Environment.ProcessorCount), model.Info);
        Assert.Equal("Hi", model.Tokenizer.Decode([.. model.Tokenizer.Encode("Hi")]));
    }

    [Fact]
    public async Task A_file_whose_size_matches_no_entry_is_refused_before_loading()
    {
        var empty = new ModelManifest([]);
        ModelFileException ex = await Assert.ThrowsAsync<ModelFileException>(() => TernaryModel.LoadAsync(_path, null, empty, TestContext.Current.CancellationToken));
        Assert.Equal(ModelFileErrorCodes.NotInManifest, ex.Code);
        Assert.Contains("its size", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_file_of_the_right_size_but_another_hash_is_refused()
    {
        var other = new ModelManifest([new("Other", new string('0', 64), PreTokenizer.Llama3, ChatFormat.BitNetB158, _length)]);
        ModelFileException ex = await Assert.ThrowsAsync<ModelFileException>(() => TernaryModel.LoadAsync(_path, null, other, TestContext.Current.CancellationToken));
        Assert.Equal(ModelFileErrorCodes.NotInManifest, ex.Code);
        Assert.Contains("SHA-256", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task The_official_manifest_does_not_list_the_test_model() =>
        Assert.Equal(
            ModelFileErrorCodes.NotInManifest,
            (await Assert.ThrowsAsync<ModelFileException>(() => TernaryModel.LoadAsync(_path, cancellationToken: TestContext.Current.CancellationToken))).Code);

    [Fact]
    public async Task Without_context_tokens_the_models_context_is_used()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(64, model.Info.ContextTokens);
    }

    [Fact]
    public async Task A_named_pipe_is_refused_promptly()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Windows has no named pipes in the file system.");
        }

        string pipe = _path + ".pipe";
        string link = _path + ".link";
        using (var mkfifo = System.Diagnostics.Process.Start("mkfifo", pipe))
        {
            await mkfifo.WaitForExitAsync(TestContext.Current.CancellationToken);
        }

        File.CreateSymbolicLink(link, pipe);
        try
        {
            foreach (string path in (string[])[pipe, link])
            {
                Task<TernaryModel> load = TernaryModel.LoadAsync(path, null, _manifest, TestContext.Current.CancellationToken);
                Assert.Same(load, await Task.WhenAny(load, Task.Delay(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken)));
                Assert.Equal(ModelFileErrorCodes.NotGguf, (await Assert.ThrowsAsync<ModelFileException>(() => load)).Code);
            }
        }
        finally
        {
            File.Delete(link);
            File.Delete(pipe);
        }
    }

    [Fact]
    public async Task A_broken_file_fails_with_its_model_file_code()
    {
        File.WriteAllBytes(_path, [1, 2, 3]);
        ModelFileException ex = await Assert.ThrowsAsync<ModelFileException>(() => Load(cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal(ModelFileErrorCodes.NotGguf, ex.Code);
    }

    [Fact]
    public async Task Loading_can_be_cancelled()
    {
        using var cancelled = new CancellationTokenSource();
        await cancelled.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Load(cancellationToken: cancelled.Token));
    }

    [Fact]
    public async Task Greedy_generation_matches_the_forward_pass_and_sampler_run_by_hand()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        List<GeneratedToken> tokens = await Collect(model.GenerateAsync(s_hello, Greedy(10), TestContext.Current.CancellationToken));

        // By hand: the same weights, prompt and greedy choice, stopping at any control token (IDs 256-258 here).
        BitNetWeights weights;
        using (IModelFile file = ModelFile.Open(_path))
        {
            weights = BitNetWeights.Load(file, TestContext.Current.CancellationToken);
        }

        var pass = new ForwardPass(weights, new ScalarTernaryKernel());
        int[] prompt = [256, .. model.Tokenizer.Encode("User: Hi"), 258, .. model.Tokenizer.Encode("Assistant: ")];
        float[] logits = [];
        foreach (int t in prompt)
        {
            logits = pass.Next(t).ToArray();
        }

        var expected = new List<int>();
        var sampler = new Sampler(SamplingOptions.Greedy);
        while (expected.Count < 10)
        {
            int next = sampler.Sample(logits, []);
            if (next >= 256)
            {
                break;
            }

            expected.Add(next);
            logits = pass.Next(next).ToArray();
        }

        Assert.Equal(expected, tokens.Select(t => t.Id));
        Assert.Equal(model.Tokenizer.Decode([.. expected]), string.Concat(tokens.Select(t => t.Text)));
    }

    [Fact]
    public async Task The_repetition_history_holds_the_prompts_text_but_not_its_control_tokens()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        var histories = new List<int[]>();
        model.CreateSampler = options => new RecordingSampler(new Sampler(options), histories);
        List<GeneratedToken> tokens = await Collect(model.GenerateAsync(s_hello, Greedy(3), TestContext.Current.CancellationToken));

        // The prompt is <bos>User: Hi<eot>Assistant: , with control tokens 256 and 258 in the tiny vocabulary.
        int[] text = [.. model.Tokenizer.Encode("User: Hi"), .. model.Tokenizer.Encode("Assistant: ")];
        Assert.Equal(text, histories[0]);
        Assert.Equal([.. text, .. tokens.Take(histories.Count - 1).Select(t => t.Id)], histories[^1]);
    }

    // Returns the given token IDs in order, whatever the logits.
    private sealed class ScriptedSampler(params int[] script) : ISampler
    {
        private int _next;

        public int Sample(ReadOnlySpan<float> logits, ReadOnlySpan<int> history) => script[_next++];
    }

    // Decision 58 (bench --ignore-end): a control token never ends the reply; the sampler picks again.
    [Fact]
    public async Task Ignoring_the_end_skips_control_tokens_and_yields_exactly_max_tokens()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        model.CreateSampler = _ => new ScriptedSampler(257, 'a', 256, 258, 'b');
        List<GeneratedToken> ignoring = await Collect(model.GenerateAsync(s_hello, Greedy(2), ignoreEnd: true, TestContext.Current.CancellationToken));
        Assert.Equal(['a', 'b'], ignoring.Select(t => t.Id));

        model.CreateSampler = _ => new ScriptedSampler(257);
        Assert.Empty(await Collect(model.GenerateAsync(s_hello, Greedy(2), TestContext.Current.CancellationToken)));
    }

    // Each control token picked gets the lowest finite score, and every other score is left as it was.
    [Fact]
    public async Task Ignoring_the_end_masks_each_picked_control_token_and_nothing_else()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        var seen = new List<float[]>();
        model.CreateSampler = _ => new LogitRecordingSampler(seen, 257, 256, 'a');
        await Collect(model.GenerateAsync(s_hello, Greedy(1), ignoreEnd: true, TestContext.Current.CancellationToken));

        Assert.Equal(3, seen.Count);
        Assert.Equal(float.MinValue, seen[1][257]);
        Assert.Equal([float.MinValue, float.MinValue], new[] { seen[2][256], seen[2][257] });
        for (int i = 0; i < seen[0].Length; i++)
        {
            if (i is not (256 or 257))
            {
                Assert.Equal(seen[0][i], seen[2][i]);
            }
        }
    }

    // With greedy decoding, ignoring the end changes nothing before the point where the reply would have ended. The
    // tiny model never picks a control token on its own, so the fifth pick is made one (257).
    [Fact]
    public async Task Ignoring_the_end_matches_normal_greedy_output_up_to_its_end()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        model.CreateSampler = options => new EndOnCallSampler(new Sampler(options), call: 5);
        List<GeneratedToken> normal = await Collect(model.GenerateAsync(s_hello, Greedy(40), TestContext.Current.CancellationToken));
        List<GeneratedToken> ignoring = await Collect(model.GenerateAsync(s_hello, Greedy(40), ignoreEnd: true, TestContext.Current.CancellationToken));

        int[] before = [.. normal.Where(t => !t.IsFlush).Select(t => t.Id)];
        int[] tokens = [.. ignoring.Where(t => !t.IsFlush).Select(t => t.Id)];
        Assert.Equal(4, before.Length);
        Assert.Equal(40, tokens.Length);
        Assert.All(tokens, id => Assert.True(id < 256));
        Assert.Equal(before, tokens.Take(4));
    }

    // PB reviews L-1, m1: a control token picked again after it was masked means every text token ties at the lowest
    // score; refused with MN4005, never a loop.
    [Fact]
    public async Task Ignoring_the_end_refuses_a_control_token_picked_again()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        model.CreateSampler = _ => new ScriptedSampler(257, 256, 257, 'a');
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(
            () => Collect(model.GenerateAsync(s_hello, Greedy(2), ignoreEnd: true, TestContext.Current.CancellationToken)));
        Assert.Equal(GenerationErrorCodes.NoTextToken, ex.Code);
    }

    // Delegates to a real sampler, except that the given call returns the control token 257.
    private sealed class EndOnCallSampler(ISampler inner, int call) : ISampler
    {
        private int _calls;

        public int Sample(ReadOnlySpan<float> logits, ReadOnlySpan<int> history) => ++_calls == call ? 257 : inner.Sample(logits, history);
    }

    // Records a copy of the logits it is given, and returns the scripted IDs in order.
    private sealed class LogitRecordingSampler(List<float[]> seen, params int[] script) : ISampler
    {
        private int _next;

        public int Sample(ReadOnlySpan<float> logits, ReadOnlySpan<int> history)
        {
            seen.Add(logits.ToArray());
            return script[_next++];
        }
    }

    // Decision 43: a reply cut off inside a character ends with one flush item, marked, that is not a token.
    [Fact]
    public async Task A_reply_ending_inside_a_character_ends_with_a_marked_flush_item()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        model.CreateSampler = _ => new ScriptedSampler(0xE4);
        List<GeneratedToken> tokens = await Collect(model.GenerateAsync(s_hello, Greedy(1), TestContext.Current.CancellationToken));
        Assert.Equal([new GeneratedToken(0xE4, ""), new GeneratedToken(0xE4, "\ufffd") { IsFlush = true }], tokens);
    }

    // A genuine token repeated, each decoding to U+FFFD on its own, is not mistaken for the flush item.
    [Fact]
    public async Task A_repeated_invalid_byte_token_is_not_a_flush_item()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        model.CreateSampler = _ => new ScriptedSampler(0xFF, 0xFF);
        List<GeneratedToken> tokens = await Collect(model.GenerateAsync(s_hello, Greedy(2), TestContext.Current.CancellationToken));
        Assert.Equal(2, tokens.Count);
        Assert.All(tokens, t => Assert.False(t.IsFlush));
    }

    // P3-T05 (decision 47): the thread count is checked like any option, reported, and does not change the reply.
    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(int.MaxValue)]
    public async Task Threads_outside_1_to_the_processor_count_is_mn4001(int threads)
    {
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(() => Load(new ModelOptions { Threads = threads }, TestContext.Current.CancellationToken));
        Assert.Equal(GenerationErrorCodes.InvalidOptions, ex.Code);
        Assert.Contains("Threads", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task The_default_is_one_thread_per_logical_processor()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(Environment.ProcessorCount, model.Info.Threads);
    }

    [Fact]
    public async Task A_reply_is_the_same_on_one_thread_and_on_all()
    {
        var options = new GenerationOptions { Sampling = new SamplingOptions { Seed = 3, Temperature = 1f, TopK = 0, TopP = 1f }, MaxTokens = 12 };
        using TernaryModel one = await Load(new ModelOptions { Threads = 1 }, TestContext.Current.CancellationToken);
        using TernaryModel all = await Load(new ModelOptions { Threads = Environment.ProcessorCount }, TestContext.Current.CancellationToken);
        Assert.Equal(1, one.Info.Threads);
        Assert.Equal(
            await Collect(one.GenerateAsync(s_hello, options, TestContext.Current.CancellationToken)),
            await Collect(all.GenerateAsync(s_hello, options, TestContext.Current.CancellationToken)));
    }

    // P3-T06: the bench's prompt length is the chat-formatted conversation, longer than the bare text.
    [Fact]
    public async Task The_prompt_token_count_is_the_formatted_conversation()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        int bare = model.Tokenizer.Encode("Hello there").Count;
        int formatted = model.PromptTokenCount([new ChatTurn(ChatTurnRole.User, "Hello there")]);
        int longer = model.PromptTokenCount([new ChatTurn(ChatTurnRole.User, "Hello there, again")]);
        Assert.True(formatted > bare, $"{formatted} formatted vs {bare} bare");
        Assert.Equal(model.Tokenizer.Encode("Hello there, again").Count - bare, longer - formatted);
    }

    // P3-R2 M1: a load that finishes after its caller cancelled is disposed, so nothing keeps its weights or threads.
    [Fact]
    public async Task A_model_whose_load_finishes_after_the_caller_cancelled_is_disposed()
    {
        var loading = new TaskCompletionSource<TernaryModel>();
        using var cancel = new CancellationTokenSource();
        Task<TernaryModel> handOver = TernaryModel.HandOverAsync(loading.Task, cancel.Token);
        await cancel.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => handOver);

        TernaryModel orphan = await Load(cancellationToken: TestContext.Current.CancellationToken);
        loading.SetResult(orphan);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => Collect(orphan.GenerateAsync(s_hello, Greedy(1), TestContext.Current.CancellationToken)));
    }

    private sealed class RecordingSampler(ISampler inner, List<int[]> histories) : ISampler
    {
        public int Sample(ReadOnlySpan<float> logits, ReadOnlySpan<int> history)
        {
            histories.Add(history.ToArray());
            return inner.Sample(logits, history);
        }
    }

    [Fact]
    public async Task Max_tokens_limits_the_reply()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        var options = new GenerationOptions { Sampling = new SamplingOptions { Seed = 1, TopK = 0, TopP = 1f, Temperature = 1f }, MaxTokens = 3 };
        List<GeneratedToken> tokens = await Collect(model.GenerateAsync(s_hello, options, TestContext.Current.CancellationToken));

        int generated = tokens.Count(t => !t.IsFlush);
        Assert.InRange(generated, 1, 3);
        Assert.DoesNotContain(tokens, t => t.Id >= 256);
    }

    [Fact]
    public async Task A_huge_max_tokens_is_bounded_by_the_context()
    {
        using TernaryModel model = await Load(new ModelOptions { ContextTokens = 32 }, TestContext.Current.CancellationToken);
        var options = new GenerationOptions { Sampling = new SamplingOptions { Seed = 5, Temperature = 1f, TopK = 0, TopP = 1f }, MaxTokens = int.MaxValue };
        try
        {
            Assert.InRange((await Collect(model.GenerateAsync(s_hello, options, TestContext.Current.CancellationToken))).Count, 0, 32);
        }
        catch (GenerationException ex)
        {
            Assert.Equal(GenerationErrorCodes.ContextFull, ex.Code);
        }
    }

    [Fact]
    public async Task Seeded_generation_is_repeatable_and_runs_concurrently()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        var options = new GenerationOptions { Sampling = new SamplingOptions { Seed = 11, TopK = 0, TopP = 1f, Temperature = 1f }, MaxTokens = 12 };
        List<GeneratedToken> alone = await Collect(model.GenerateAsync(s_hello, options, TestContext.Current.CancellationToken));

        // Two generations held open at once, read in alternation, each give the same tokens as one run alone.
        await using IAsyncEnumerator<GeneratedToken> a = model.GenerateAsync(s_hello, options, TestContext.Current.CancellationToken).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        await using IAsyncEnumerator<GeneratedToken> b = model.GenerateAsync(s_hello, options, TestContext.Current.CancellationToken).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        var fromA = new List<GeneratedToken>();
        var fromB = new List<GeneratedToken>();
        bool moreA = true, moreB = true;
        while (moreA || moreB)
        {
            if (moreA && (moreA = await a.MoveNextAsync()))
            {
                fromA.Add(a.Current);
            }

            if (moreB && (moreB = await b.MoveNextAsync()))
            {
                fromB.Add(b.Current);
            }
        }

        Assert.NotEmpty(alone);
        Assert.Equal(alone, fromA);
        Assert.Equal(alone, fromB);
    }

    [Fact]
    public async Task Cancelling_stops_the_stream()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        using var cancel = new CancellationTokenSource();
        int seen = 0;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
        {
            await foreach (GeneratedToken _ in model.GenerateAsync(s_hello, new GenerationOptions { Sampling = new SamplingOptions { Seed = 2, Temperature = 1f, TopK = 0, TopP = 1f }, MaxTokens = 40 }, cancel.Token))
            {
                seen++;
                await cancel.CancelAsync();
            }
        });
        Assert.Equal(1, seen);
    }

    // Tokens the worker produced before the cancellation must not reach the caller after it.
    [Fact]
    public async Task Cancelling_with_tokens_already_buffered_delivers_no_more()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        using var cancel = new CancellationTokenSource();
        var options = new GenerationOptions { Sampling = new SamplingOptions { Seed = 2, Temperature = 1f, TopK = 0, TopP = 1f }, MaxTokens = 40 };
        IAsyncEnumerator<GeneratedToken> tokens = model.GenerateAsync(s_hello, options, cancel.Token).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        try
        {
            Assert.True(await tokens.MoveNextAsync());

            // The tiny model makes a token in well under a millisecond, so the worker runs ahead and buffers.
            await Task.Delay(300, TestContext.Current.CancellationToken);
            await cancel.CancelAsync();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => await tokens.MoveNextAsync());
        }
        finally
        {
            await tokens.DisposeAsync();
        }
    }

    [Fact]
    public async Task Stopping_early_ends_the_worker()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        await foreach (GeneratedToken _ in model.GenerateAsync(s_hello, new GenerationOptions { Sampling = new SamplingOptions { Seed = 2, Temperature = 1f, TopK = 0, TopP = 1f }, MaxTokens = 40 }, TestContext.Current.CancellationToken))
        {
            break;
        }

        // Disposal of the enumerator awaited the worker; a second generation runs normally afterwards.
        Assert.NotNull(await Collect(model.GenerateAsync(s_hello, Greedy(2), TestContext.Current.CancellationToken)));
    }

    [Fact]
    public async Task A_huge_message_is_refused_quickly_on_the_worker()
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        IAsyncEnumerable<GeneratedToken> stream = model.GenerateAsync([new(ChatTurnRole.User, new string('a', 10_000_000))], Greedy(5), TestContext.Current.CancellationToken);
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(() => Collect(stream));
        Assert.Equal(GenerationErrorCodes.ContextFull, ex.Code);

        // Measured at a few milliseconds; the limit only guards against encoding the whole text again.
        Assert.True(stopwatch.Elapsed < TimeSpan.FromSeconds(2), $"took {stopwatch.Elapsed}");
    }

    [Fact]
    public async Task A_prompt_that_does_not_fit_is_mn4002()
    {
        using TernaryModel model = await Load(new ModelOptions { ContextTokens = 8 }, TestContext.Current.CancellationToken);
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(() => Collect(model.GenerateAsync([new(ChatTurnRole.User, "a long enough message")], Greedy(5), TestContext.Current.CancellationToken)));
        Assert.Equal(GenerationErrorCodes.ContextFull, ex.Code);
    }

    [Fact]
    public async Task Filling_the_context_delivers_the_tokens_then_reports_mn4002()
    {
        // The prompt "<bos>User: Hi<eot>Assistant: " is 1 + 8 + 1 + 11 = 21 tokens (no merges in the tiny vocabulary).
        // A 24-token context feeds 3 more positions, so the 4th generated token is the last before MN4002.
        using TernaryModel model = await Load(new ModelOptions { ContextTokens = 24 }, TestContext.Current.CancellationToken);
        var tokens = new List<GeneratedToken>();
        var options = new GenerationOptions { Sampling = new SamplingOptions { Seed = 5, Temperature = 1f, TopK = 0, TopP = 1f }, MaxTokens = 50 };
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(async () =>
        {
            await foreach (GeneratedToken token in model.GenerateAsync(s_hello, options, TestContext.Current.CancellationToken))
            {
                tokens.Add(token);
            }
        });

        Assert.Equal(GenerationErrorCodes.ContextFull, ex.Code);

        int generated = tokens.Count(t => !t.IsFlush);
        Assert.Equal(4, generated);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public async Task Max_tokens_below_1_is_mn4001(int maxTokens)
    {
        using TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(() => Collect(model.GenerateAsync(s_hello, Greedy(maxTokens), TestContext.Current.CancellationToken)));
        Assert.Equal(GenerationErrorCodes.InvalidOptions, ex.Code);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(65)]
    public async Task Context_tokens_outside_the_model_range_is_mn4001(int contextTokens) =>
        Assert.Equal(GenerationErrorCodes.InvalidOptions, (await Assert.ThrowsAsync<GenerationException>(() => Load(new ModelOptions { ContextTokens = contextTokens }, TestContext.Current.CancellationToken))).Code);

    // PB-T06 (P3 review n8): the file overload reports option errors through its task, as the hub overload does, so a
    // caller that keeps the task and awaits it later sees the error there, not at the call.
    [Fact]
    public async Task Option_errors_arrive_through_the_task()
    {
        Task<TernaryModel> contextTask = Load(new ModelOptions { ContextTokens = 1 }, TestContext.Current.CancellationToken);
        Task<TernaryModel> threadsTask = Load(new ModelOptions { Threads = Environment.ProcessorCount + 1 }, TestContext.Current.CancellationToken);
        Assert.True(contextTask.IsFaulted);
        Task<TernaryModel> pathTask = TernaryModel.LoadAsync("", null, _manifest, TestContext.Current.CancellationToken);
        Assert.True(pathTask.IsFaulted);
        await Assert.ThrowsAsync<ArgumentException>(() => pathTask);
        Assert.True(threadsTask.IsFaulted);
        Assert.Equal(GenerationErrorCodes.InvalidOptions, (await Assert.ThrowsAsync<GenerationException>(() => contextTask)).Code);
        Assert.Equal(GenerationErrorCodes.InvalidOptions, (await Assert.ThrowsAsync<GenerationException>(() => threadsTask)).Code);
    }

    [Fact]
    public async Task A_fault_after_tokens_were_delivered_reaches_the_caller_after_them()
    {
        // Seed 5 is known to run past 4 tokens without a control token (the MN4002 test above).
        GenerationOptions Seeded(int maxTokens) => new() { Sampling = new SamplingOptions { Seed = 5, Temperature = 1f, TopK = 0, TopP = 1f }, MaxTokens = maxTokens };
        var kernel = new FaultingKernel();
        // One thread: the kernel counts its calls, which several threads would split and race on (P3-T05).
        using TernaryModel model = await TernaryModel.LoadAsync(_path, new ModelOptions { Threads = 1 }, _manifest, TestContext.Current.CancellationToken, kernel);

        // A 3-token reply feeds the prompt and 2 replied tokens; the next kernel call is the first one it never made.
        List<GeneratedToken> reference = await Collect(model.GenerateAsync(s_hello, Seeded(3), TestContext.Current.CancellationToken));
        Assert.True(reference.Count >= 3);
        kernel.FailAfter(kernel.Calls);

        var tokens = new List<GeneratedToken>();
        InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
        {
            await foreach (GeneratedToken token in model.GenerateAsync(s_hello, Seeded(50), TestContext.Current.CancellationToken))
            {
                tokens.Add(token);
            }
        });

        // The reference may end with an item that only flushes an unfinished character; a failed stream is not flushed.
        Assert.Same(FaultingKernel.Fault, ex);
        Assert.Equal(reference.Take(3), tokens);
    }

    [Fact]
    public async Task Disposing_releases_the_weights_even_while_the_model_is_kept()
    {
        TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        WeakReference weights = WeightsOf(model);
        await model.DisposeAsync();
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        Assert.False(weights.IsAlive);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => Collect(model.GenerateAsync(s_hello, Greedy(1), TestContext.Current.CancellationToken)));
        GC.KeepAlive(model);
    }

    // Separate and not inlined, so no strong reference to the weights is left in the caller's frame.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference WeightsOf(TernaryModel model) =>
        new(typeof(TernaryModel).GetField("_weights", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(model));

    [Fact]
    public async Task Disposing_the_model_lets_a_running_generation_finish()
    {
        TernaryModel model = await Load(cancellationToken: TestContext.Current.CancellationToken);
        List<GeneratedToken> reference = await Collect(model.GenerateAsync(s_hello, Greedy(10), TestContext.Current.CancellationToken));
        Assert.NotEmpty(reference);

        var tokens = new List<GeneratedToken>();
        await foreach (GeneratedToken token in model.GenerateAsync(s_hello, Greedy(10), TestContext.Current.CancellationToken))
        {
            if (tokens.Count == 0)
            {
                model.Dispose();
            }

            tokens.Add(token);
        }

        Assert.Equal(reference, tokens);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => Collect(model.GenerateAsync(s_hello, Greedy(1), TestContext.Current.CancellationToken)));
    }

    // The scalar kernel, failing on every call after a set number; the count is exact because a generation runs
    // on one worker thread and finishes before Collect returns.
    private sealed class FaultingKernel : ITernaryKernel
    {
        public static readonly InvalidOperationException Fault = new("injected kernel fault");

        private readonly ScalarTernaryKernel _inner = new();
        private long _limit = long.MaxValue;

        public string Name => "faulting";

        public long Calls { get; private set; }

        public void FailAfter(long calls)
        {
            _limit = calls;
            Calls = 0;
        }

        public void MultiplyRows(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, Span<int> output)
        {
            if (++Calls > _limit)
            {
                throw Fault;
            }

            _inner.MultiplyRows(packedRows, activations, output);
        }

        public void MultiplyRowsBatch(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, int tokens, Span<int> output)
        {
            if (++Calls > _limit)
            {
                throw Fault;
            }

            _inner.MultiplyRowsBatch(packedRows, activations, tokens, output);
        }
    }

    [Fact]
    public void Turns_and_tokens_do_not_print_their_text()
    {
        Assert.DoesNotContain("secret", new ChatTurn(ChatTurnRole.User, "secret").ToString(), StringComparison.Ordinal);
        Assert.DoesNotContain("secret", new GeneratedToken(5, "secret").ToString(), StringComparison.Ordinal);
    }
}

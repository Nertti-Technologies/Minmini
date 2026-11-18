using System.Security.Cryptography;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Minmini.Testing;
using Minmini.Tokenizer;
using Xunit;

namespace Minmini.Extensions.AI.Tests;

/// <summary>P4-T02: the <c>IChatClient</c> adapter and DI registration, on the tiny synthetic model.</summary>
public sealed class ChatClientTests : IAsyncLifetime
{
    private static readonly ChatMessage[] s_hello = [new(ChatRole.User, "Hi")];
    private static readonly ChatTurn[] s_helloTurns = [new(ChatTurnRole.User, "Hi")];

    private readonly string _path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
    private readonly ModelManifest _manifest;
    private TernaryModel _model = null!;

    public ChatClientTests()
    {
        byte[] bytes = GgufBuilder.TinyChatModel().Build();
        File.WriteAllBytes(_path, bytes);
        _manifest = new ModelManifest([new("Tiny test model", Convert.ToHexStringLower(SHA256.HashData(bytes)), PreTokenizer.Llama3, ChatFormat.BitNetB158, bytes.Length)]);
    }

    public async ValueTask InitializeAsync() => _model = await LoadTiny(TestContext.Current.CancellationToken);

    public async ValueTask DisposeAsync()
    {
        await _model.DisposeAsync();
        File.Delete(_path);
    }

    private Task<TernaryModel> LoadTiny(CancellationToken cancellationToken) => TernaryModel.LoadAsync(_path, null, _manifest, cancellationToken);

    private async Task<string> ModelText(IReadOnlyList<ChatTurn> turns, GenerationOptions options)
    {
        var text = new System.Text.StringBuilder();
        await foreach (GeneratedToken token in _model.GenerateAsync(turns, options, TestContext.Current.CancellationToken))
        {
            text.Append(token.Text);
        }

        return text.ToString();
    }

    private static readonly ChatOptions s_greedy = new() { Temperature = 0f, MaxOutputTokens = 10 };

    [Fact]
    public async Task Streaming_gives_the_models_text_then_a_finish_reason_and_usage()
    {
        IChatClient chat = _model.AsChatClient();
        var updates = new List<ChatResponseUpdate>();
        await foreach (ChatResponseUpdate update in chat.GetStreamingResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken))
        {
            updates.Add(update);
        }

        string expected = await ModelText(s_helloTurns, new GenerationOptions { Sampling = SamplingOptions.Greedy, MaxTokens = 10 });
        Assert.Equal(expected, string.Concat(updates.Select(u => u.Text)));
        Assert.All(updates, u => Assert.Equal(ChatRole.Assistant, u.Role));
        Assert.All(updates, u => Assert.Equal("Tiny test model", u.ModelId));
        Assert.Single(updates.Select(u => u.ResponseId).Distinct());
        Assert.NotNull(updates[^1].FinishReason);
        Assert.Single(updates[^1].Contents.OfType<UsageContent>());
    }

    [Fact]
    public async Task A_reply_cut_by_max_output_tokens_finishes_with_length()
    {
        // Seed 5 is known to run past 4 tokens without ending (the core MN4002 test).
        var options = new ChatOptions { Temperature = 1f, TopK = 0, TopP = 1f, Seed = 5, MaxOutputTokens = 3 };
        ChatResponse response = await _model.AsChatClient().GetResponseAsync(s_hello, options, TestContext.Current.CancellationToken);
        Assert.Equal(ChatFinishReason.Length, response.FinishReason);
        Assert.Equal(3, response.Usage?.OutputTokenCount);
        Assert.Equal(ChatRole.Assistant, Assert.Single(response.Messages).Role);
        Assert.Equal(
            await ModelText(s_helloTurns, new GenerationOptions { Sampling = new SamplingOptions { Temperature = 1f, TopK = 0, TopP = 1f, Seed = 5 }, MaxTokens = 3 }),
            response.Text);
    }

    [Fact]
    public async Task Instructions_are_a_system_turn()
    {
        IChatClient chat = _model.AsChatClient();
        ChatResponse withInstructions = await chat.GetResponseAsync(s_hello, new ChatOptions { Temperature = 0f, MaxOutputTokens = 8, Instructions = "Be brief." }, TestContext.Current.CancellationToken);
        Assert.Equal(
            await ModelText([new(ChatTurnRole.System, "Be brief."), .. s_helloTurns], new GenerationOptions { Sampling = SamplingOptions.Greedy, MaxTokens = 8 }),
            withInstructions.Text);
    }

    [Fact]
    public async Task A_seed_repeats_and_a_negative_seed_works()
    {
        IChatClient chat = _model.AsChatClient();
        var options = new ChatOptions { Seed = -7, MaxOutputTokens = 8 };
        ChatResponse first = await chat.GetResponseAsync(s_hello, options, TestContext.Current.CancellationToken);
        ChatResponse second = await chat.GetResponseAsync(s_hello, options, TestContext.Current.CancellationToken);
        Assert.Equal(first.Text, second.Text);
    }

    [Fact]
    public async Task An_earlier_reply_can_be_sent_back_as_history()
    {
        IChatClient chat = _model.AsChatClient();
        // Two-token replies keep both turns inside the tiny model's 64-token context.
        var options = new ChatOptions { Temperature = 0f, MaxOutputTokens = 2 };
        List<ChatMessage> history = [.. s_hello];
        history.AddMessages(await chat.GetResponseAsync(history, options, TestContext.Current.CancellationToken));
        Assert.Contains(history[^1].Contents, c => c is TextContent);
        history.Add(new ChatMessage(ChatRole.User, "Ok"));
        ChatResponse next = await chat.GetResponseAsync(history, options, TestContext.Current.CancellationToken);
        Assert.NotNull(next.FinishReason);
    }

    public static TheoryData<string, ChatMessage> UnsupportedMessages => new()
    {
        { "tool role", new ChatMessage(ChatRole.Tool, "result") },
        { "image", new ChatMessage(ChatRole.User, [new TextContent("look"), new DataContent(new byte[] { 1, 2, 3 }, "image/png")]) },
        { "tool call", new ChatMessage(ChatRole.Assistant, [new FunctionCallContent("call-1", "lookup")]) },
        { "custom role", new ChatMessage(new ChatRole("narrator"), "Once") },
    };

    [Theory]
    [MemberData(nameof(UnsupportedMessages))]
    public async Task Content_the_model_cannot_read_is_mn4004(string what, ChatMessage message)
    {
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(() => _model.AsChatClient().GetResponseAsync([message], s_greedy, TestContext.Current.CancellationToken));
        Assert.True(ex.Code == GenerationErrorCodes.UnsupportedContent, what);
    }

    public static TheoryData<string, ChatOptions> UnsupportedOptions => new()
    {
        { "Tools", new ChatOptions { Tools = [AIFunctionFactory.Create(() => 1, "one")] } },
        { "ResponseFormat", new ChatOptions { ResponseFormat = ChatResponseFormat.Json } },
        { "StopSequences", new ChatOptions { StopSequences = ["."] } },
        { "FrequencyPenalty", new ChatOptions { FrequencyPenalty = 0.5f } },
        { "PresencePenalty", new ChatOptions { PresencePenalty = 0.5f } },
        { "ConversationId", new ChatOptions { ConversationId = "abc" } },
        { "AdditionalProperties", new ChatOptions { AdditionalProperties = new() { ["x"] = 1 } } },
        { "ModelId", new ChatOptions { ModelId = "some-other-model" } },
        { "Temperature", new ChatOptions { Temperature = -1f } },
        { "MaxOutputTokens", new ChatOptions { MaxOutputTokens = 0 } },

        // P4-R1 m1, m7: refusals that had no test, and two that were missing.
        { "Reasoning", new ChatOptions { Reasoning = new() } },
        { "ContinuationToken", new ChatOptions { AllowBackgroundResponses = true } },
        { "RawRepresentationFactory", new ChatOptions { RawRepresentationFactory = _ => null } },
        { "ToolMode", new ChatOptions { ToolMode = ChatToolMode.RequireAny } },
        { "AllowMultipleToolCalls", new ChatOptions { AllowMultipleToolCalls = false } },
    };

    [Theory]
    [MemberData(nameof(UnsupportedOptions))]
    public async Task Options_the_model_cannot_honour_are_mn4001(string option, ChatOptions options)
    {
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(() => _model.AsChatClient().GetResponseAsync(s_hello, options, TestContext.Current.CancellationToken));
        Assert.Equal(GenerationErrorCodes.InvalidOptions, ex.Code);
        Assert.Contains(option, ex.Message, StringComparison.Ordinal);
    }

    // P4-R1 m2: text that is not well-formed UTF-16 is the caller's content, so it has a code.
    [Fact]
    public async Task An_unpaired_surrogate_is_mn4004()
    {
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(() => _model.AsChatClient().GetResponseAsync("a\uD800b", s_greedy, TestContext.Current.CancellationToken));
        Assert.Equal(GenerationErrorCodes.UnsupportedContent, ex.Code);
    }

    // P4-R2 L5: a caller's role text never reaches the message, so it cannot forge log lines.
    [Fact]
    public async Task A_custom_role_is_not_quoted_in_the_error()
    {
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(() => _model.AsChatClient().GetResponseAsync([new ChatMessage(new ChatRole("x\nINFO forged"), "hi")], s_greedy, TestContext.Current.CancellationToken));
        Assert.DoesNotContain("forged", ex.Message, StringComparison.Ordinal);
    }

    // P4-R1 m7: usage figures inside an earlier reply are metadata, accepted rather than refused.
    [Fact]
    public async Task Usage_content_in_the_history_is_accepted()
    {
        ChatMessage earlier = new(ChatRole.Assistant, [new TextContent("Hello."), new UsageContent(new UsageDetails { OutputTokenCount = 2 })]);
        Assert.NotNull((await _model.AsChatClient().GetResponseAsync([.. s_hello, earlier, new ChatMessage(ChatRole.User, "Again")], s_greedy, TestContext.Current.CancellationToken)).FinishReason);
    }

    [Theory]
    [InlineData("None")]
    [InlineData("Auto")]
    public async Task Tool_mode_none_or_auto_without_tools_is_accepted(string mode)
    {
        var options = new ChatOptions { MaxOutputTokens = 2, Temperature = 0f, ToolMode = mode == "None" ? ChatToolMode.None : ChatToolMode.Auto };
        Assert.NotNull((await _model.AsChatClient().GetResponseAsync(s_hello, options, TestContext.Current.CancellationToken)).FinishReason);
    }

    [Fact]
    public async Task Supported_options_and_a_matching_model_id_are_accepted()
    {
        var options = new ChatOptions { ModelId = "Tiny test model", ResponseFormat = ChatResponseFormat.Text, TopK = 5, TopP = 0.9f, Temperature = 0.5f, Seed = 1, MaxOutputTokens = 2 };
        Assert.NotNull((await _model.AsChatClient().GetResponseAsync(s_hello, options, TestContext.Current.CancellationToken)).FinishReason);
    }

    [Fact]
    public void Get_service_describes_the_client_and_gives_the_model()
    {
        IChatClient chat = _model.AsChatClient();
        ChatClientMetadata metadata = Assert.IsType<ChatClientMetadata>(chat.GetService(typeof(ChatClientMetadata)));
        Assert.Equal("minmini", metadata.ProviderName);
        Assert.Equal("Tiny test model", metadata.DefaultModelId);
        Assert.Same(_model, chat.GetService(typeof(TernaryModel)));
        Assert.Same(chat, chat.GetService(typeof(IChatClient)));
        Assert.Null(chat.GetService(typeof(TernaryModel), "key"));
        Assert.Null(chat.GetService(typeof(string)));
    }

    [Fact]
    public async Task Disposing_the_client_leaves_the_model_usable()
    {
        _model.AsChatClient().Dispose();
        Assert.NotNull((await _model.AsChatClient().GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken)).FinishReason);
    }

    [Fact]
    public void Add_minmini_with_a_model_registers_it_and_a_chat_client()
    {
        var services = new ServiceCollection();
        services.AddMinmini(_model);
        ServiceDescriptor model = Assert.Single(services, d => d.ServiceType == typeof(TernaryModel));
        Assert.Same(_model, model.ImplementationInstance);
        ServiceDescriptor chat = Assert.Single(services, d => d.ServiceType == typeof(IChatClient));
        Assert.Equal(ServiceLifetime.Singleton, chat.Lifetime);
        Assert.Same(_model, Assert.IsAssignableFrom<IChatClient>(chat.ImplementationFactory!(null!)).GetService(typeof(TernaryModel)));
    }

    [Fact]
    public void Add_minmini_with_a_source_registers_a_lazy_singleton_that_loads_nothing_yet()
    {
        var services = new ServiceCollection();
        services.AddMinmini(ModelSource.FromFile("/nowhere/model.gguf"));
        ServiceDescriptor chat = Assert.Single(services);
        Assert.Equal(ServiceLifetime.Singleton, chat.Lifetime);
        using var client = (IChatClient)chat.ImplementationFactory!(null!);
        Assert.IsType<LazyChatClient>(client);
        Assert.Null(client.GetService(typeof(TernaryModel)));
    }

    [Fact]
    public async Task The_lazy_client_loads_once_for_concurrent_requests_and_owns_the_model()
    {
        int loads = 0;
        var gate = new TaskCompletionSource();
        var client = new LazyChatClient(ModelSource.FromFile(_path), null, async (_, _, c) =>
        {
            Interlocked.Increment(ref loads);
            await gate.Task;
            return await LoadTiny(c);
        });

        Task<ChatResponse> first = client.GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken);
        Task<ChatResponse> second = client.GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken);
        gate.SetResult();
        Assert.Equal((await first).Text, (await second).Text);
        Assert.Equal(1, loads);

        TernaryModel model = Assert.IsType<TernaryModel>(client.GetService(typeof(TernaryModel)));
        client.Dispose();
        await Assert.ThrowsAsync<ObjectDisposedException>(() => model.AsChatClient().GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => client.GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task A_failed_load_is_reported_and_tried_again()
    {
        int loads = 0;
        using var client = new LazyChatClient(
            ModelSource.FromFile(_path),
            null,
            (_, _, c) => Interlocked.Increment(ref loads) == 1 ? Task.FromException<TernaryModel>(new DownloadException(DownloadErrorCodes.Transfer, "offline")) : LoadTiny(c),
            retryAfter: TimeSpan.Zero);

        DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() => client.GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken));
        Assert.Equal(DownloadErrorCodes.Transfer, ex.Code);
        Assert.NotNull((await client.GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken)).FinishReason);
        Assert.Equal(2, loads);
    }

    // P4-R2 M2: a lasting failure, such as a checksum mismatch, must not cost a full download per request.
    [Fact]
    public async Task A_failed_load_is_reported_without_retrying_until_the_back_off_ends()
    {
        int loads = 0;
        using var client = new LazyChatClient(
            ModelSource.FromFile(_path),
            null,
            (_, _, _) =>
            {
                Interlocked.Increment(ref loads);
                return Task.FromException<TernaryModel>(new DownloadException(DownloadErrorCodes.Checksum, "wrong bytes"));
            },
            retryAfter: TimeSpan.FromHours(1));

        for (int i = 0; i < 4; i++)
        {
            DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() => client.GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken));
            Assert.Equal(DownloadErrorCodes.Checksum, ex.Code);
        }

        Assert.Equal(1, loads);
    }

    // P4-R1 m3: disposing the client stops a load still running, such as a download.
    [Fact]
    public async Task Disposing_while_loading_cancels_the_load()
    {
        var seen = new TaskCompletionSource<CancellationToken>();
        var client = new LazyChatClient(ModelSource.FromFile(_path), null, async (_, _, c) =>
        {
            seen.SetResult(c);
            await Task.Delay(Timeout.Infinite, c);
            throw new InvalidOperationException("unreachable");
        });

        Task<ChatResponse> waiting = client.GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken);
        CancellationToken token = await seen.Task;
        Assert.False(token.IsCancellationRequested);
        client.Dispose();
        Assert.True(token.IsCancellationRequested);
        await Assert.ThrowsAnyAsync<Exception>(() => waiting);
    }

    [Fact]
    public async Task A_caller_that_cancels_stops_waiting_but_not_the_load()
    {
        var gate = new TaskCompletionSource();
        using var client = new LazyChatClient(ModelSource.FromFile(_path), null, async (_, _, c) =>
        {
            await gate.Task;
            return await LoadTiny(c);
        });

        using var cancel = new CancellationTokenSource();
        Task<ChatResponse> cancelled = client.GetResponseAsync(s_hello, s_greedy, cancel.Token);
        await cancel.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelled);
        gate.SetResult();
        Assert.NotNull((await client.GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken)).FinishReason);
    }

    [Fact]
    public async Task Disposing_while_loading_disposes_the_model_when_it_arrives()
    {
        var loaded = new TaskCompletionSource<TernaryModel>();
        var client = new LazyChatClient(ModelSource.FromFile(_path), null, (_, _, _) => loaded.Task);
        Task<ChatResponse> waiting = client.GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken);
        client.Dispose();

        TernaryModel model = await LoadTiny(TestContext.Current.CancellationToken);
        loaded.SetResult(model);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => waiting);

        // The load runs on the thread pool (P4-R1 n10), so the model is disposed soon after it arrives, not inside
        // SetResult: wait for it, within a limit.
        var deadline = System.Diagnostics.Stopwatch.StartNew();
        while (!await IsDisposed(model) && deadline.Elapsed < TimeSpan.FromSeconds(10))
        {
            await Task.Delay(20, TestContext.Current.CancellationToken);
        }

        await Assert.ThrowsAsync<ObjectDisposedException>(() => model.AsChatClient().GetResponseAsync(s_hello, s_greedy, TestContext.Current.CancellationToken));
    }

    private static async Task<bool> IsDisposed(TernaryModel model)
    {
        try
        {
            await model.AsChatClient().GetResponseAsync(s_hello, new ChatOptions { MaxOutputTokens = 1, Temperature = 0f }, TestContext.Current.CancellationToken);
            return false;
        }
        catch (ObjectDisposedException)
        {
            return true;
        }
    }
}

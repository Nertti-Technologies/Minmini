using System.Buffers;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Channels;
using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Tokenizer;

namespace Minmini;

/// <summary>
/// A loaded BitNet b1.58 model. Weights are read-only after loading, so several generations can run at once; each
/// runs on its own dedicated thread, never on a caller's thread-pool thread, and checks cancellation every token.
/// </summary>
public sealed class TernaryModel : IDisposable, IAsyncDisposable
{
    private BitNetWeights? _weights;
    private readonly ITernaryKernel _kernel;
    private readonly BpeTokenizer _tokenizer;
    private readonly ChatTemplate _chat;
    private readonly int _contextTokens;
    private readonly RowWorkers _workers;

    private TernaryModel(BitNetWeights weights, ITernaryKernel kernel, BpeTokenizer tokenizer, ChatTemplate chat, ModelInfo info, RowWorkers workers)
    {
        _weights = weights;
        _workers = workers;
        _kernel = kernel;
        _tokenizer = tokenizer;
        _chat = chat;
        Info = info;
        _contextTokens = info.ContextTokens;
    }

    /// <summary>What was loaded.</summary>
    public ModelInfo Info { get; }

    /// <summary>The model's tokenizer.</summary>
    public ModelTokenizer Tokenizer => _tokenizer;

    /// <summary>
    /// Tokens the conversation becomes in the model's chat format, including the assistant prefix the reply follows:
    /// the positions processed before the first reply token. For <c>minmini bench</c>'s prompt speed (P3-T06); see the
    /// coupling note in Minmini.Core.csproj.
    /// </summary>
    internal int PromptTokenCount(IReadOnlyList<ChatTurn> messages)
    {
        _chat.TryEncode(messages, int.MaxValue, CancellationToken.None, out IReadOnlyList<int> tokens);
        return tokens.Count;
    }

    // Tests replace this to see what a sampler is given; the product always uses the real one.
    internal Func<SamplingOptions, ISampler> CreateSampler { get; set; } = options => new Sampler(options);

    /// <summary>
    /// Loads a model file on a dedicated thread: validates it (MN1xxx), refuses a file whose size or SHA-256 matches
    /// no entry in the shipped manifest (MN1011), and loads its weights. The file is read once, and the SHA-256 is of
    /// exactly the bytes loaded (decision 27). If <paramref name="cancellationToken"/> is cancelled the task ends at
    /// once, even while the operating system is still opening the file.
    /// </summary>
    public static Task<TernaryModel> LoadAsync(string path, ModelOptions? options = null, CancellationToken cancellationToken = default) =>
        LoadAsync(path, options, ModelManifest.Shipped, cancellationToken);

    /// <summary>
    /// Loads a model from a file or the model hub. A hub model is downloaded once into the cache over HTTPS from the
    /// hub's own hosts, checked against the shipped manifest's length and SHA-256 (MN5xxx on failure), and then
    /// loaded as a file, which checks the SHA-256 again (decision 27). A cached model needs no network access; a
    /// damaged cached copy is deleted and reported (MN5004), so loading again downloads it afresh.
    /// </summary>
    public static Task<TernaryModel> LoadAsync(ModelSource source, ModelOptions? options = null, CancellationToken cancellationToken = default) =>
        LoadAsync(source, options, ModelManifest.Shipped, ModelDownloader.CreateHandler, ModelDownloader.DefaultIdleTimeout, cancellationToken);

    // Tests pass their own manifest, a fake network and a short stall limit, and can act just before a cached file is
    // opened.
    internal static async Task<TernaryModel> LoadAsync(
        ModelSource source, ModelOptions? options, ModelManifest manifest, Func<HttpMessageHandler> createHandler, TimeSpan idleTimeout, CancellationToken cancellationToken, Action? beforeOpen = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        options ??= new ModelOptions();
        if (source.FilePath is not null)
        {
            return await LoadAsync(source.FilePath, options, manifest, cancellationToken).ConfigureAwait(false);
        }

        // Options are checked before anything is downloaded.
        if (options.ContextTokens is < 2)
        {
            throw InvalidContextTokens(options.ContextTokens.Value, "2 to the model's context length");
        }

        ValidateThreads(options);

        ModelManifestEntry entry = manifest.FindRepository(source.Repository!) ?? throw new DownloadException(
            DownloadErrorCodes.UnknownModel,
            $"the repository '{Printable(source.Repository!)}' holds no model Minmini supports. Use microsoft/bitnet-b1.58-2B-4T-gguf, or load a file.");
        string path = ModelCache.PathFor(options.CacheDirectory, entry);

        // At most two attempts: the second follows only when another load changed the cached file under this one
        // (P4 top-up review m1, m2).
        for (int attempt = 1; ; attempt++)
        {
            if (!File.Exists(path))
            {
                // A second load of the same model waits here for the first one's download, then finds the file.
                using FileStream held = await ModelCache.LockAsync(path, cancellationToken).ConfigureAwait(false);
                if (!File.Exists(path))
                {
                    using HttpMessageHandler handler = createHandler();
                    await new ModelDownloader(handler, idleTimeout).DownloadAsync(entry, path, options.DownloadProgress, cancellationToken).ConfigureAwait(false);
                }
            }

            FileStamp? loaded = FileStamp.Of(path);
            beforeOpen?.Invoke();
            try
            {
                return await LoadAsync(path, options, manifest, cancellationToken).ConfigureAwait(false);
            }
            catch (ModelFileException) when (attempt == 1 && (loaded is null || !File.Exists(path)))
            {
                // Another load deleted a damaged copy between the check above and the open (or before the stamp, even
                // if a third load has put a fresh copy back since): try again, downloading it afresh if it is missing.
            }
            catch (ModelFileException ex) when (ex.Code != ModelFileErrorCodes.Io)
            {
                // The file was checked when it was downloaded, so any other model-file error means the copy was
                // changed or damaged since: truncated, emptied, overwritten or edited (P4-R1 M1). Deleting it lets the
                // next load download it afresh. MN1009 is left alone: the file could not be read at all (permissions,
                // a lock, a special file), which deleting would not fix and might make worse.
                bool replaced;
                try
                {
                    // Under the lock, so a download another load has just started is not deleted with it. The wait is
                    // cancellable; a cancelled load leaves the file, and the next load finds it damaged again.
                    using FileStream held = await ModelCache.LockAsync(path, cancellationToken).ConfigureAwait(false);

                    // Deleted only if it is still the copy that failed: another load may have replaced it with a
                    // fresh, verified download while this one waited.
                    replaced = FileStamp.Of(path) != loaded;
                    if (!replaced)
                    {
                        File.Delete(path);
                    }
                }
                catch (Exception deleteError) when (deleteError is IOException or UnauthorizedAccessException)
                {
                    throw new DownloadException(DownloadErrorCodes.Checksum, $"the cached copy of '{entry.Name}' at {path} is damaged and could not be deleted: {deleteError.Message} Delete it, then load again.", ex);
                }

                if (!replaced)
                {
                    throw new DownloadException(DownloadErrorCodes.Checksum, $"the cached copy of '{entry.Name}' was damaged and has been deleted. Load again to download it afresh.", ex);
                }

                if (attempt > 1)
                {
                    throw new DownloadException(DownloadErrorCodes.Checksum, $"the cached copy of '{entry.Name}' was damaged and another load replaced it while this one waited. Load again.", ex);
                }
            }
        }
    }

    // A file's identity for the damaged-copy check: a replacement is written to a new file and moved into place, so
    // its last-write time differs even when its length does not.
    private readonly record struct FileStamp(long Length, DateTime LastWriteUtc)
    {
        public static FileStamp? Of(string path)
        {
            var file = new FileInfo(path);
            return file.Exists ? new FileStamp(file.Length, file.LastWriteTimeUtc) : null;
        }
    }

    // A kernel other than the scalar one comes only from tests, which pass one that fails on purpose.
    // Async, so a wrong argument or option is reported through the task, as the hub overload reports it (PB-T06,
    // P3 review n8).
    internal static async Task<TernaryModel> LoadAsync(string path, ModelOptions? options, ModelManifest manifest, CancellationToken cancellationToken, ITernaryKernel? kernel = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        options ??= new ModelOptions();
        if (options.ContextTokens is < 2)
        {
            throw InvalidContextTokens(options.ContextTokens.Value, "2 to the model's context length");
        }

        ValidateThreads(options);

        return await HandOverAsync(OnDedicatedThread(() => Load(path, options, manifest, kernel ?? KernelSelector.Select(), cancellationToken), cancellationToken), cancellationToken).ConfigureAwait(false);
    }

    private static TernaryModel Load(string path, ModelOptions options, ModelManifest manifest, ITernaryKernel kernel, CancellationToken cancellationToken)
    {
        using ModelFileReader reader = ModelFileReader.Open(path);

        // Everything that can be decided from the header is decided before about a gigabyte of weights is read.
        if (!manifest.HasLength(reader.Length))
        {
            throw NotInManifest("its size");
        }

        int modelContext = reader.Hyperparameters.ContextLength;
        int contextTokens = options.ContextTokens ?? modelContext;
        if (contextTokens > modelContext)
        {
            throw InvalidContextTokens(contextTokens, $"2 to the model's context length ({modelContext})");
        }

        (BitNetWeights weights, string sha256) = BitNetWeights.Read(reader, cancellationToken);
        ModelManifestEntry entry = manifest.Find(sha256) ?? throw NotInManifest("its SHA-256");
        BpeTokenizer tokenizer = BpeTokenizer.Create(reader.Tokenizer, entry.PreTokenizer);
        ChatTemplate chat = ChatTemplate.Create(tokenizer, entry.ChatFormat);

        // Created last, so a load that fails leaves no threads behind.
        var workers = new RowWorkers(options.Threads ?? Environment.ProcessorCount);
        var info = new ModelInfo(entry.Name, kernel.Name, contextTokens, weights.Hyperparameters.VocabularySize, workers.Threads);
        return new TernaryModel(weights, kernel, tokenizer, chat, info, workers);
    }

    /// <summary>
    /// Generates the assistant's reply to a conversation, token by token. The stream ends when the model produces a
    /// control token (decision 28) or after <see cref="GenerationOptions.MaxTokens"/>. A conversation that does not
    /// fit in the context is MN4002, found while it is encoded on the worker thread, so the caller's thread is never
    /// held; if the context fills during the reply, every token so far is delivered and then MN4002 is thrown.
    /// </summary>
    /// <remarks>
    /// Like any async iterator, nothing is checked or started until the first <c>MoveNextAsync</c>. Dispose the
    /// enumerator (<c>await foreach</c> does): an enumerator dropped without disposal leaves its worker running until
    /// the reply ends. Each generation holds a thread and a key-value cache, so hosts serving many users should limit
    /// how many run at once.
    /// </remarks>
    public IAsyncEnumerable<GeneratedToken> GenerateAsync(
        IReadOnlyList<ChatTurn> messages,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default) =>
        GenerateAsync(messages, options, ignoreEnd: false, cancellationToken);

    /// <summary>
    /// As above. With <paramref name="ignoreEnd"/> the reply never ends at a control token: one the sampler picks is
    /// given the lowest score and the sampler picks again, so exactly <see cref="GenerationOptions.MaxTokens"/> tokens
    /// come out unless the context fills. Only for <c>minmini bench --ignore-end</c>, so both engines in a benchmark
    /// generate the same number of tokens (decision 58).
    /// </summary>
    internal async IAsyncEnumerable<GeneratedToken> GenerateAsync(
        IReadOnlyList<ChatTurn> messages,
        GenerationOptions? options,
        bool ignoreEnd,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        BitNetWeights weights = Volatile.Read(ref _weights) ?? throw new ObjectDisposedException(nameof(TernaryModel));
        ArgumentNullException.ThrowIfNull(messages);
        options ??= new GenerationOptions();
        if (options.MaxTokens < 1)
        {
            throw new GenerationException(GenerationErrorCodes.InvalidOptions, $"MaxTokens must be at least 1, but is {options.MaxTokens}.");
        }

        ISampler sampler = CreateSampler(options.Sampling);
        Channel<GeneratedToken> channel = Channel.CreateUnbounded<GeneratedToken>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        Task worker = OnDedicatedThread(() => Generate(weights, messages, sampler, options.MaxTokens, ignoreEnd, channel.Writer, stop.Token), CancellationToken.None);
        try
        {
            await foreach (GeneratedToken token in channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                // The reader checks the token only when it has to wait; the worker may have buffered tokens ahead.
                cancellationToken.ThrowIfCancellationRequested();
                yield return token;
            }
        }
        finally
        {
            // The caller finished, stopped early or cancelled: stop the worker and wait for its thread to end. Its
            // errors reach the caller through the channel, so only cancellation is left to observe here.
            await stop.CancelAsync().ConfigureAwait(false);
            try
            {
                await worker.ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
            }
        }
    }

    /// <summary>
    /// Releases the model: new generations throw <see cref="ObjectDisposedException"/>, and the model no longer holds
    /// its weights, so their memory is freed once generations already running have finished with them, even if the
    /// model object itself is kept. Generations already running are not stopped: each finishes its reply (at most its
    /// token limit) on its own generation thread, without the worker threads, so more slowly than
    /// <see cref="ModelInfo.Threads"/> suggests; cancel their tokens to stop them sooner.
    /// </summary>
    public void Dispose()
    {
        Volatile.Write(ref _weights, null);

        // Generations still running finish on their own thread; the workers end once no work is left.
        _workers.Dispose();
    }

    /// <summary>Same as <see cref="Dispose"/>, for <c>await using</c>; nothing is awaited.</summary>
    public ValueTask DisposeAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }

    // Runs on the worker thread: encode, prompt, then one token per step until a control token, the limit, or
    // cancellation.
    private void Generate(BitNetWeights weights, IReadOnlyList<ChatTurn> messages, ISampler sampler, int maxTokens, bool ignoreEnd, ChannelWriter<GeneratedToken> writer, CancellationToken cancellationToken)
    {
        try
        {
            // At least one position must be left for the reply.
            IReadOnlyList<int> prompt;
            bool fits;
            try
            {
                fits = _chat.TryEncode(messages, _contextTokens - 1, cancellationToken, out prompt);
            }
            catch (UnsupportedContentException)
            {
                // Text that is not well-formed UTF-16 (an unpaired surrogate) or a role outside the enum: the caller's
                // content, so it gets a code (P4-R1 m2).
                throw new GenerationException(GenerationErrorCodes.UnsupportedContent, "a message is not valid text (it holds an unpaired UTF-16 surrogate) or has an unknown role. Send well-formed text with the system, user or assistant role.");
            }

            if (!fits)
            {
                throw new GenerationException(
                    GenerationErrorCodes.ContextFull,
                    $"the conversation does not fit in the context of {_contextTokens} tokens, which must leave room for a reply. Shorten the conversation or load with a larger ContextTokens.");
            }

            var pass = new ForwardPass(weights, _kernel, _contextTokens, workers: _workers);

            // The context bounds the history, however large MaxTokens is. The history feeds the repetition penalty and
            // holds text tokens only: penalising the prompt's control tokens would make ending the reply less likely
            // (P2-R3c). Replied tokens are never control tokens, because any control token ends the reply.
            var history = new List<int>((int)Math.Min(_contextTokens, (long)prompt.Count + maxTokens));

            // Only the last prompt position needs logits; the others skip the output head (P2-R3e) and go through in
            // batches, each weight row read once per batch (decision 52). The logits are the pass's own buffer, read by
            // the sampler before the next token overwrites it, so nothing is copied per token (P3-T07). The chat
            // format always yields at least the begin-of-text token.
            int[] batch = new int[ForwardPass.MaxBatch];
            for (int start = 0; start < prompt.Count - 1; start += batch.Length)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int count = Math.Min(batch.Length, prompt.Count - 1 - start);
                for (int i = 0; i < count; i++)
                {
                    batch[i] = prompt[start + i];
                }

                pass.Advance(batch.AsSpan(0, count), cancellationToken);
            }

            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<float> logits = pass.Next(prompt[prompt.Count - 1]);
            foreach (int token in prompt)
            {
                if (!_chat.EndsReply(token))
                {
                    history.Add(token);
                }
            }

            TokenStreamDecoder decoder = _tokenizer.CreateStreamDecoder();
            int last = -1;
            float[]? masked = null;
            for (int produced = 0; produced < maxTokens; produced++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int next = sampler.Sample(logits, CollectionsMarshal.AsSpan(history));
                if (_chat.EndsReply(next))
                {
                    if (!ignoreEnd)
                    {
                        break;
                    }

                    next = SampleIgnoringEnd(sampler, logits, next, history, ref masked);
                }

                writer.TryWrite(new GeneratedToken(next, decoder.Append(next)));
                last = next;
                history.Add(next);
                if (produced + 1 == maxTokens)
                {
                    break;
                }

                if (pass.Position >= _contextTokens)
                {
                    Flush(decoder, last, writer);
                    throw new GenerationException(
                        GenerationErrorCodes.ContextFull,
                        $"the conversation reached the context length of {_contextTokens} tokens before the reply ended. Load with a larger ContextTokens or shorten the conversation.");
                }

                logits = pass.Next(next);
            }

            Flush(decoder, last, writer);
            writer.TryComplete();
        }
        catch (Exception ex)
        {
            writer.TryComplete(ex);
        }
    }

    // Picks again with every control token chosen so far at the lowest finite score (the sampler refuses non-finite
    // logits), until it picks a text token. A control token picked again is already at that score, so every text token
    // is too (a tie): refused with MN4005 rather than looping (PB reviews L-1, m1). So each pass masks a different
    // control token and the loop ends within the number of control tokens. Only for bench --ignore-end; the copy is
    // made only on a step where a control token was picked.
    private int SampleIgnoringEnd(ISampler sampler, ReadOnlySpan<float> logits, int chosen, List<int> history, ref float[]? masked)
    {
        masked ??= new float[logits.Length];
        logits.CopyTo(masked);
        while (_chat.EndsReply(chosen))
        {
            if (masked[chosen] == float.MinValue)
            {
                throw new GenerationException(
                    GenerationErrorCodes.NoTextToken,
                    "every text token scored the lowest possible value, so the reply cannot continue past its end. The file is corrupt or not a supported model. Use the published BitNet b1.58 GGUF file.");
            }

            masked[chosen] = float.MinValue;
            chosen = sampler.Sample(masked, CollectionsMarshal.AsSpan(history));
        }

        return chosen;
    }

    private static void Flush(TokenStreamDecoder decoder, int last, ChannelWriter<GeneratedToken> writer)
    {
        string rest = decoder.Flush();
        if (rest.Length > 0)
        {
            writer.TryWrite(new GeneratedToken(last, rest) { IsFlush = true });
        }
    }

    // Caller text quoted in a message, made safe for a terminal or log, and cut to a length a repository name never
    // exceeds. Replaced with '?': control characters such as newlines (P4-R2 L5), format characters such as bidi
    // overrides, line and paragraph separators, which some viewers treat as new lines, and unpaired surrogates (P4
    // top-up review L1). The cut never splits a surrogate pair.
    internal static string Printable(string text)
    {
        const int Longest = 96;
        var shown = new StringBuilder(Math.Min(text.Length, Longest) + 1);
        int index = 0;
        while (index < text.Length)
        {
            // Whole characters, so a format character outside the basic plane (tag characters, U+E0001 and up) is
            // classified like any other, and a surrogate pair is never cut.
            bool valid = Rune.DecodeFromUtf16(text.AsSpan(index), out Rune rune, out int used) == OperationStatus.Done;
            if (shown.Length + used > Longest)
            {
                return shown.Append('…').ToString();
            }

            bool safe = valid && Rune.GetUnicodeCategory(rune) is not (UnicodeCategory.Control or UnicodeCategory.Format or UnicodeCategory.LineSeparator or UnicodeCategory.ParagraphSeparator);
            if (safe)
            {
                shown.Append(text, index, used);
            }
            else
            {
                shown.Append('?', valid ? 1 : used);
            }

            index += used;
        }

        return shown.ToString();
    }

    private static void ValidateThreads(ModelOptions options)
    {
        if (options.Threads is int threads && (threads < 1 || threads > Environment.ProcessorCount))
        {
            throw new GenerationException(GenerationErrorCodes.InvalidOptions, $"Threads must be from 1 to {Environment.ProcessorCount} (this machine's logical processors), but is {threads}.");
        }
    }

    private static GenerationException InvalidContextTokens(int value, string range) =>
        new(GenerationErrorCodes.InvalidOptions, $"ContextTokens must be from {range}, but is {value}.");

    private static ModelFileException NotInManifest(string what) => new(
        ModelFileErrorCodes.NotInManifest,
        $"the file is a valid model file, but {what} matches no model Minmini supports. Use the published BitNet b1.58 GGUF file.");

    // CPU-bound work gets its own thread, so a long load or generation never holds a thread-pool thread.
    // WaitAsync lets the caller go on cancellation even if the open itself is stuck in the operating system. A load
    // that still finishes after the caller has gone builds a model nobody owns; it is disposed here, so its weights
    // and worker threads are not kept for the life of the process (P3-R2 M1).
    internal static async Task<TernaryModel> HandOverAsync(Task<TernaryModel> loading, CancellationToken cancellationToken)
    {
        try
        {
            return await loading.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            _ = loading.ContinueWith(
                static task =>
                {
                    if (task.IsCompletedSuccessfully)
                    {
                        task.Result.Dispose();
                    }
                    else
                    {
                        // Observed, so a failure nobody waits for is not an unobserved task exception.
                        _ = task.Exception;
                    }
                },
                CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
            throw;
        }
    }

    private static Task<T> OnDedicatedThread<T>(Func<T> work, CancellationToken cancellationToken) =>
        Task.Factory.StartNew(work, cancellationToken, TaskCreationOptions.LongRunning, TaskScheduler.Default);

    private static Task OnDedicatedThread(Action work, CancellationToken cancellationToken) =>
        Task.Factory.StartNew(work, cancellationToken, TaskCreationOptions.LongRunning, TaskScheduler.Default);
}

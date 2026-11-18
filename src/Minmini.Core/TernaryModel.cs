using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Threading.Channels;
using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Tokenizer;

namespace Minmini.Core;

/// <summary>
/// A loaded BitNet b1.58 model. Weights are read-only after loading, so several generations can run at once; each
/// runs on its own dedicated thread, never on a caller's thread-pool thread, and checks cancellation every token.
/// </summary>
public sealed class TernaryModel : IDisposable
{
    private readonly BitNetWeights _weights;
    private readonly ITernaryKernel _kernel;
    private readonly ChatTemplate _chat;
    private readonly int _contextTokens;
    private volatile bool _disposed;

    private TernaryModel(BitNetWeights weights, ITernaryKernel kernel, BpeTokenizer tokenizer, ChatTemplate chat, ModelInfo info)
    {
        _weights = weights;
        _kernel = kernel;
        Tokenizer = tokenizer;
        _chat = chat;
        Info = info;
        _contextTokens = info.ContextTokens;
    }

    /// <summary>What was loaded.</summary>
    public ModelInfo Info { get; }

    /// <summary>The model's tokenizer.</summary>
    public ITokenizer Tokenizer { get; }

    /// <summary>
    /// Loads a model file: validates it (MN1xxx), checks its SHA-256 against the shipped manifest to choose its
    /// tokenizer and chat format (MN2xxx if it is not listed), and loads its weights. Runs on dedicated threads.
    /// </summary>
    public static Task<TernaryModel> LoadAsync(string path, ModelOptions? options = null, CancellationToken cancellationToken = default) =>
        LoadAsync(path, options, ModelManifest.Shipped, cancellationToken);

    internal static async Task<TernaryModel> LoadAsync(string path, ModelOptions? options, ModelManifest manifest, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        options ??= new ModelOptions();

        // Hashing and loading both read the whole file, so they run side by side; if either fails, the other stops.
        using var failFast = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        Task<string> hash = OnDedicatedThread(() => Sha256(path, failFast.Token), failFast.Token);
        Task<(BitNetWeights, TokenizerMetadata)> load = OnDedicatedThread(
            () =>
            {
                using IModelFile file = ModelFile.Open(path);
                return (BitNetWeights.Load(file, failFast.Token), file.Tokenizer);
            },
            failFast.Token);
        foreach (Task task in (Task[])[hash, load])
        {
            _ = task.ContinueWith(_ => failFast.Cancel(), CancellationToken.None, TaskContinuationOptions.OnlyOnFaulted, TaskScheduler.Default);
        }

        // A failure surfaces as itself; the other task's resulting cancellation is not reported over it.
        await Task.WhenAll(hash, load).ConfigureAwait(false);
        string sha256 = hash.Result;
        (BitNetWeights weights, TokenizerMetadata tokenizerMetadata) = load.Result;

        ModelManifestEntry? entry = manifest.Find(sha256);
        BpeTokenizer tokenizer = BpeTokenizer.Create(tokenizerMetadata, entry?.PreTokenizer);

        // Without a manifest entry this throws MN2004, so the entry exists from here on.
        ChatTemplate chat = ChatTemplate.Create(tokenizer, entry?.ChatFormat);
        string name = entry?.Name ?? throw new System.Diagnostics.UnreachableException();

        int modelContext = weights.Hyperparameters.ContextLength;
        int contextTokens = options.ContextTokens ?? modelContext;
        if (contextTokens < 2 || contextTokens > modelContext)
        {
            throw new GenerationException(
                GenerationErrorCodes.InvalidOptions,
                $"ContextTokens must be from 2 to the model's context length ({modelContext}), but is {contextTokens}.");
        }

        var kernel = new ScalarTernaryKernel();
        var info = new ModelInfo(name, kernel.Name, contextTokens, weights.Hyperparameters.VocabularySize);
        return new TernaryModel(weights, kernel, tokenizer, chat, info);
    }

    /// <summary>
    /// Generates the assistant's reply to a conversation, token by token. The stream ends at an end-of-turn token or
    /// after <see cref="GenerationOptions.MaxTokens"/>. A prompt that does not fit in the context is MN4002; if the
    /// context fills during the reply, every token so far is delivered and then MN4002 is thrown.
    /// </summary>
    public async IAsyncEnumerable<GeneratedToken> GenerateAsync(
        IReadOnlyList<ChatMessage> messages,
        GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(messages);
        options ??= new GenerationOptions();
        if (options.MaxTokens < 1)
        {
            throw new GenerationException(GenerationErrorCodes.InvalidOptions, $"MaxTokens must be at least 1, but is {options.MaxTokens}.");
        }

        var sampler = new Sampler(options.Sampling);
        IReadOnlyList<int> prompt = _chat.Encode(messages);
        if (prompt.Count >= _contextTokens)
        {
            throw new GenerationException(
                GenerationErrorCodes.ContextFull,
                $"the prompt is {prompt.Count} tokens; the context holds {_contextTokens}, which must leave room for a reply. Shorten the conversation or load with a larger ContextTokens.");
        }

        Channel<GeneratedToken> channel = Channel.CreateUnbounded<GeneratedToken>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        Task worker = OnDedicatedThread(() => Generate(prompt, sampler, options.MaxTokens, channel.Writer, stop.Token), CancellationToken.None);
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

    /// <summary>Releases the model. Generations already running finish with the weights they hold.</summary>
    public void Dispose() => _disposed = true;

    // Runs on the worker thread: prompt, then one token per step until a stop token, the limit, or cancellation.
    private void Generate(IReadOnlyList<int> prompt, Sampler sampler, int maxTokens, ChannelWriter<GeneratedToken> writer, CancellationToken cancellationToken)
    {
        try
        {
            var pass = new ForwardPass(_weights, _kernel, _contextTokens);
            var history = new List<int>(prompt.Count + maxTokens);
            float[] logits = [];
            foreach (int token in prompt)
            {
                cancellationToken.ThrowIfCancellationRequested();
                logits = pass.Next(token).ToArray();
                history.Add(token);
            }

            TokenStreamDecoder decoder = Tokenizer.CreateStreamDecoder();
            int last = -1;
            for (int produced = 0; produced < maxTokens; produced++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int next = sampler.Sample(logits, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(history));
                if (_chat.StopTokens.Contains(next))
                {
                    break;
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

                logits = pass.Next(next).ToArray();
            }

            Flush(decoder, last, writer);
            writer.TryComplete();
        }
        catch (Exception ex)
        {
            writer.TryComplete(ex);
        }
    }

    private static void Flush(TokenStreamDecoder decoder, int last, ChannelWriter<GeneratedToken> writer)
    {
        string rest = decoder.Flush();
        if (rest.Length > 0)
        {
            writer.TryWrite(new GeneratedToken(last, rest));
        }
    }

    // Hashes in 1 MiB chunks on the calling (dedicated) thread, checking cancellation between chunks.
    private static string Sha256(string path, CancellationToken cancellationToken)
    {
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 0, FileOptions.SequentialScan);
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            byte[] buffer = new byte[1 << 20];
            int read;
            while ((read = stream.Read(buffer)) > 0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                sha.AppendData(buffer, 0, read);
            }

            return Convert.ToHexStringLower(sha.GetHashAndReset());
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            throw new ModelFileException(ModelFileErrorCodes.Io, $"the model file could not be read: {ex.Message} Check that the file exists and is readable.", ex);
        }
    }

    // CPU-bound work gets its own thread, so a long load or generation never holds a thread-pool thread.
    private static Task<T> OnDedicatedThread<T>(Func<T> work, CancellationToken cancellationToken) =>
        Task.Factory.StartNew(work, cancellationToken, TaskCreationOptions.LongRunning, TaskScheduler.Default);

    private static Task OnDedicatedThread(Action work, CancellationToken cancellationToken) =>
        Task.Factory.StartNew(work, cancellationToken, TaskCreationOptions.LongRunning, TaskScheduler.Default);
}

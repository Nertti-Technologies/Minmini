namespace Minmini;

/// <summary>Options for loading a model.</summary>
public sealed record ModelOptions
{
    /// <summary>Longest conversation, prompt and reply together, in tokens; null means the model's context length.</summary>
    public int? ContextTokens { get; init; }

    /// <summary>
    /// Folder for models downloaded from the hub; null means the per-user cache (macOS <c>~/Library/Caches/Minmini</c>,
    /// Linux <c>$XDG_CACHE_HOME/minmini</c> or <c>~/.cache/minmini</c>, Windows <c>%LOCALAPPDATA%\Minmini\Cache</c>).
    /// </summary>
    public string? CacheDirectory { get; init; }

    /// <summary>Receives download progress, about once per MiB and at the end; not called when the model is cached.</summary>
    public IProgress<ModelDownloadProgress>? DownloadProgress { get; init; }

    /// <summary>
    /// Threads that compute each token, counting the generation's own thread; null means one per logical processor.
    /// From 1 to <see cref="Environment.ProcessorCount"/>; otherwise MN4001. Concurrent generations share these
    /// threads. The thread count does not change the output, only the speed.
    /// </summary>
    public int? Threads { get; init; }
}

/// <summary>How much of a model download has arrived.</summary>
/// <param name="BytesReceived">Bytes received so far.</param>
/// <param name="TotalBytes">The model file's length from the manifest.</param>
public readonly record struct ModelDownloadProgress(long BytesReceived, long TotalBytes);

/// <summary>Options for one generation.</summary>
public sealed record GenerationOptions
{
    /// <summary>How each token is chosen.</summary>
    public SamplingOptions Sampling { get; init; } = new();

    /// <summary>Most tokens to generate, at least 1.</summary>
    public int MaxTokens { get; init; } = 512;
}

/// <summary>What was loaded.</summary>
/// <param name="Name">Model name from the manifest.</param>
/// <param name="Kernel">Ternary kernel in use.</param>
/// <param name="ContextTokens">Longest conversation, in tokens, for this load.</param>
/// <param name="VocabularySize">Number of token IDs.</param>
public sealed record ModelInfo(string Name, string Kernel, int ContextTokens, int VocabularySize)
{
    /// <summary>Threads that compute each token, counting the generation's own thread (<see cref="ModelOptions.Threads"/>).</summary>
    public int Threads { get; init; } = 1;
}

/// <summary>One generated token and the text it completes.</summary>
/// <param name="Id">Token ID.</param>
/// <param name="Text">The characters this token completes; empty while a character spans several tokens. When a
/// reply ends inside a character, one last item with <see cref="IsFlush"/> set carries U+FFFD for the unfinished
/// bytes.</param>
public readonly record struct GeneratedToken(int Id, string Text)
{
    /// <summary>
    /// True only for the final item that flushes a character left unfinished when the reply ended: it repeats the
    /// previous ID, its text is U+FFFD, and it is not a new token, so token counts leave it out (decision 43).
    /// </summary>
    public bool IsFlush { get; init; }

    /// <summary>Gives the ID and the text's length only, so logging a token never logs what was generated.</summary>
    public override string ToString() => $"GeneratedToken {{ Id = {Id}, Text = ({Text?.Length ?? 0} characters) }}";
}

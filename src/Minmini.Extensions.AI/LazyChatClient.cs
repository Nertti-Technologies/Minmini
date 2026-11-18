using System.Runtime.CompilerServices;
using Microsoft.Extensions.AI;

namespace Minmini.Extensions.AI;

/// <summary>
/// <c>IChatClient</c> that loads its model on first use, so registering it never blocks a thread on a load that can
/// take seconds or, with a download, minutes. The load runs once and is shared; a caller that cancels stops waiting
/// without stopping the load. A failed load is reported to every request for <paramref name="retryAfter"/>, then the
/// next request tries again, so a lasting failure does not repeat a 1.2 GB download per request (P4-R2 M2). The client
/// owns the model: disposing it stops a load still running and disposes the model.
/// </summary>
internal sealed class LazyChatClient(
    ModelSource source,
    ModelOptions? options,
    Func<ModelSource, ModelOptions?, CancellationToken, Task<TernaryModel>> load,
    TimeSpan? retryAfter = null)
    : IChatClient
{
    /// <summary>How long a failed load is reported before the next request tries again. An estimate: long enough
    /// that a burst of requests causes one attempt, short enough that a fixed network is noticed soon.</summary>
    public static readonly TimeSpan DefaultRetryAfter = TimeSpan.FromSeconds(30);

    private readonly Lock _gate = new();
    private readonly CancellationTokenSource _stop = new();
    private readonly TimeSpan _retryAfter = retryAfter ?? DefaultRetryAfter;
    private Task<TernaryModel>? _loading;
    private long _failedAt;
    private bool _disposed;

    public async Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default)
    {
        TernaryModel model = await ModelAsync(cancellationToken).ConfigureAwait(false);
        return await new MinminiChatClient(model).GetResponseAsync(messages, options, cancellationToken).ConfigureAwait(false);
    }

    public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        TernaryModel model = await ModelAsync(cancellationToken).ConfigureAwait(false);
        await foreach (ChatResponseUpdate update in new MinminiChatClient(model).GetStreamingResponseAsync(messages, options, cancellationToken).ConfigureAwait(false))
        {
            yield return update;
        }
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        TernaryModel? loaded = Loaded();
        return serviceKey is not null ? null
            : serviceType == typeof(ChatClientMetadata) ? new ChatClientMetadata(MinminiChatClient.ProviderName, null, loaded?.Info.Name)
            : serviceType == typeof(TernaryModel) ? loaded
            : serviceType.IsInstanceOfType(this) ? this
            : null;
    }

    public void Dispose()
    {
        Task<TernaryModel>? loading;
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            loading = _loading;
            _loading = null;
        }

        // Stops a load still running, such as a download (P4-R1 m3).
        _stop.Cancel();
        _stop.Dispose();

        // A load still running is disposed when it finishes, so its weights are not kept by nobody.
        loading?.ContinueWith(
            static task =>
            {
                if (task.IsCompletedSuccessfully)
                {
                    task.Result.Dispose();
                }
            },
            CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);
    }

    private async Task<TernaryModel> ModelAsync(CancellationToken cancellationToken)
    {
        Task<TernaryModel> loading;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_loading is null || (_loading.IsFaulted || _loading.IsCanceled) && FailureIsOld())
            {
                // Not the caller's token: one caller giving up must not cancel the load the others wait for. Only
                // disposal stops it.
                _failedAt = 0;
                // Started on the thread pool, so the load's synchronous first part (cache folder creation and checks,
                // file-system calls) runs outside this lock rather than on the requesting thread (P4-R1 n10).
                CancellationToken stop = _stop.Token;
                _loading = Task.Run(() => load(source, options, stop), CancellationToken.None);
                _loading.ContinueWith(
                    task =>
                    {
                        // Observed here, so a failure nobody waits for is not an unobserved task exception.
                        _ = task.Exception;
                        lock (_gate)
                        {
                            _failedAt = System.Diagnostics.Stopwatch.GetTimestamp();
                        }
                    },
                    CancellationToken.None,
                    TaskContinuationOptions.NotOnRanToCompletion | TaskContinuationOptions.ExecuteSynchronously,
                    TaskScheduler.Default);
            }

            loading = _loading;
        }

        TernaryModel model = await loading.WaitAsync(cancellationToken).ConfigureAwait(false);

        // A request that waited while the client was disposed gets the disposal, not a model about to be released.
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
        }

        return model;
    }

    // Called under the gate.
    private bool FailureIsOld() =>
        _failedAt != 0 && System.Diagnostics.Stopwatch.GetElapsedTime(_failedAt) >= _retryAfter;

    private TernaryModel? Loaded()
    {
        lock (_gate)
        {
            return _loading is { IsCompletedSuccessfully: true } done ? done.Result : null;
        }
    }
}

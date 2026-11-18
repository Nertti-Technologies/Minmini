using System.Runtime.CompilerServices;
using Microsoft.Extensions.AI;

namespace Minmini.Extensions.AI;

/// <summary>
/// <c>IChatClient</c> that loads its model on first use, so registering it never blocks a thread on a load that can
/// take seconds or, with a download, minutes. The load runs once and is shared; a caller that cancels stops waiting
/// without stopping the load; a failed load is tried again by the next call. The client owns the model and disposes
/// it, also when disposed while the load is still running.
/// </summary>
internal sealed class LazyChatClient(ModelSource source, ModelOptions? options, Func<ModelSource, ModelOptions?, CancellationToken, Task<TernaryModel>> load)
    : IChatClient
{
    private readonly Lock _gate = new();
    private Task<TernaryModel>? _loading;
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
            _disposed = true;
            loading = _loading;
            _loading = null;
        }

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
            if (_loading is null || _loading.IsFaulted || _loading.IsCanceled)
            {
                // Not the caller's token: one caller giving up must not cancel the load the others wait for.
                _loading = load(source, options, CancellationToken.None);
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

    private TernaryModel? Loaded()
    {
        lock (_gate)
        {
            return _loading is { IsCompletedSuccessfully: true } done ? done.Result : null;
        }
    }
}

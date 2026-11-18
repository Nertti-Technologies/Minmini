using System.Runtime.CompilerServices;
using Microsoft.Extensions.AI;
using Minmini.Tokenizer;

namespace Minmini.Extensions.AI;

/// <summary>
/// <c>IChatClient</c> over a loaded model. The client does not own the model: disposing it leaves the model loaded,
/// and the model must outlive the client.
/// </summary>
internal sealed class MinminiChatClient(TernaryModel model) : IChatClient
{
    public const string ProviderName = "minmini";

    public async Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default) =>
        await GetStreamingResponseAsync(messages, options, cancellationToken).ToChatResponseAsync(cancellationToken).ConfigureAwait(false);

    public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        IReadOnlyList<ChatTurn> turns = ChatTranslation.Turns(messages, options);
        GenerationOptions generation = ChatTranslation.Generation(options, model.Info);
        string responseId = Guid.NewGuid().ToString("N");
        DateTimeOffset createdAt = DateTimeOffset.UtcNow;
        int items = 0;
        bool lastIsFlush = false;
        int lastId = -1;
        await foreach (GeneratedToken token in model.GenerateAsync(turns, generation, cancellationToken).ConfigureAwait(false))
        {
            // The model's documented end-of-reply item repeats the previous ID with U+FFFD; it is not a new token.
            lastIsFlush = token.Id == lastId && token.Text == "�";
            lastId = token.Id;
            items++;
            if (token.Text.Length > 0)
            {
                yield return Update(responseId, createdAt, [new TextContent(token.Text)]);
            }
        }

        int produced = lastIsFlush ? items - 1 : items;
        ChatResponseUpdate last = Update(responseId, createdAt, [new UsageContent(new UsageDetails { OutputTokenCount = produced })]);
        last.FinishReason = produced >= generation.MaxTokens ? ChatFinishReason.Length : ChatFinishReason.Stop;
        yield return last;
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is not null ? null
            : serviceType == typeof(ChatClientMetadata) ? new ChatClientMetadata(ProviderName, null, model.Info.Name)
            : serviceType == typeof(TernaryModel) ? model
            : serviceType.IsInstanceOfType(this) ? this
            : null;
    }

    public void Dispose()
    {
    }

    private ChatResponseUpdate Update(string responseId, DateTimeOffset createdAt, IList<AIContent> contents) => new(ChatRole.Assistant, contents)
    {
        ResponseId = responseId,
        MessageId = responseId,
        CreatedAt = createdAt,
        ModelId = model.Info.Name,
    };
}

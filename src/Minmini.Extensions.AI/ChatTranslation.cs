using Microsoft.Extensions.AI;
using Minmini.Tokenizer;

namespace Minmini.Extensions.AI;

/// <summary>
/// Turns <c>IChatClient</c> messages and options into a Minmini conversation and generation options. Anything the
/// model cannot honour is refused with a stable code, never ignored: MN4004 for message content, MN4001 for options.
/// Message metadata that is not part of the conversation's words (<c>AuthorName</c>, <c>AdditionalProperties</c>,
/// text annotations) is not read: the model's chat format has no place for it.
/// </summary>
internal static class ChatTranslation
{
    public static IReadOnlyList<ChatTurn> Turns(IEnumerable<ChatMessage> messages, ChatOptions? options)
    {
        ArgumentNullException.ThrowIfNull(messages);
        var turns = new List<ChatTurn>();
        if (!string.IsNullOrEmpty(options?.Instructions))
        {
            turns.Add(new ChatTurn(ChatTurnRole.System, options.Instructions));
        }

        int index = 0;
        foreach (ChatMessage message in messages)
        {
            ArgumentNullException.ThrowIfNull(message, nameof(messages));
            ChatTurnRole role = message.Role == ChatRole.System ? ChatTurnRole.System
                : message.Role == ChatRole.User ? ChatTurnRole.User
                : message.Role == ChatRole.Assistant ? ChatTurnRole.Assistant
                // The role's own text is not quoted: it is the caller's, and could carry newlines into logs (P4-R2 L5).
                : throw Unsupported($"message {index} has a role other than system, user or assistant");

            foreach (AIContent content in message.Contents)
            {
                // Usage figures travel inside earlier replies; they are metadata, not words of the conversation.
                if (content is not TextContent and not UsageContent)
                {
                    throw Unsupported($"message {index} holds {content.GetType().Name}; the model reads text only");
                }
            }

            turns.Add(new ChatTurn(role, message.Text));
            index++;
        }

        return turns;
    }

    public static GenerationOptions Generation(ChatOptions? options, ModelInfo model)
    {
        if (options is null)
        {
            return new GenerationOptions();
        }

        Refuse(options.MaxOutputTokens is < 1, nameof(options.MaxOutputTokens), $"to {options.MaxOutputTokens}, which is below 1");
        Refuse(options.Tools is { Count: > 0 }, nameof(options.Tools), "tool calling is not supported");
        Refuse(options.ToolMode is not null && options.ToolMode != ChatToolMode.None && options.ToolMode != ChatToolMode.Auto, nameof(options.ToolMode), "a tool call cannot be required: tool calling is not supported");
        Refuse(options.AllowMultipleToolCalls is not null, nameof(options.AllowMultipleToolCalls), "tool calling is not supported");
        Refuse(options.ResponseFormat is not null and not ChatResponseFormatText, nameof(options.ResponseFormat), "only plain text replies are supported");
        Refuse(options.StopSequences is { Count: > 0 }, nameof(options.StopSequences), "stop sequences are not supported; the reply ends at the model's end-of-turn token or MaxOutputTokens");
        Refuse(options.FrequencyPenalty is not null, nameof(options.FrequencyPenalty), "not supported");
        Refuse(options.PresencePenalty is not null, nameof(options.PresencePenalty), "not supported");
        Refuse(options.Reasoning is not null, nameof(options.Reasoning), "the model has no reasoning settings");
        Refuse(options.ConversationId is not null, nameof(options.ConversationId), "Minmini keeps no conversation state; send the whole conversation each time");
        Refuse(options.ContinuationToken is not null || options.AllowBackgroundResponses is true, nameof(options.ContinuationToken), "background responses are not supported");
        Refuse(options.RawRepresentationFactory is not null, nameof(options.RawRepresentationFactory), "there is no underlying provider option type");
        Refuse(options.AdditionalProperties is { Count: > 0 }, nameof(options.AdditionalProperties), "Minmini defines no additional properties");
        Refuse(
            options.ModelId is not null && !string.Equals(options.ModelId, model.Name, StringComparison.Ordinal),
            nameof(options.ModelId),
            $"this client serves '{model.Name}' only");

        var sampling = new SamplingOptions();
        sampling = sampling with
        {
            Temperature = options.Temperature ?? sampling.Temperature,
            TopP = options.TopP ?? sampling.TopP,
            TopK = options.TopK ?? sampling.TopK,

            // The seed's bits are kept as they are, so a negative seed is as repeatable as a positive one.
            Seed = options.Seed is long seed ? unchecked((ulong)seed) : null,
        };

        return new GenerationOptions { Sampling = sampling, MaxTokens = options.MaxOutputTokens ?? new GenerationOptions().MaxTokens };
    }

    private static void Refuse(bool condition, string option, string why)
    {
        if (condition)
        {
            throw new GenerationException(GenerationErrorCodes.InvalidOptions, $"ChatOptions.{option} is set, but {why}.");
        }
    }

    private static GenerationException Unsupported(string what) =>
        new(GenerationErrorCodes.UnsupportedContent, $"{what}. Send text messages with the system, user or assistant role.");
}

namespace Minmini.Tokenizer;

/// <summary>Who wrote a chat message.</summary>
public enum ChatTurnRole
{
    /// <summary>Instructions that frame the conversation.</summary>
    System,

    /// <summary>The person using the model.</summary>
    User,

    /// <summary>The model.</summary>
    Assistant,
}

/// <summary>One message of a conversation.</summary>
/// <param name="Role">Who wrote it.</param>
/// <param name="Content">Its text, which is always encoded as plain text.</param>
public sealed record ChatTurn(ChatTurnRole Role, string Content)
{
    /// <summary>Names the role and the length only, so logging a turn never logs what was said.</summary>
    public override string ToString() => $"ChatTurn {{ Role = {Role}, Content = ({Content?.Length ?? 0} characters) }}";
}

/// <summary>Chat formats Minmini can build prompts in. A model's manifest entry names its format (decision 24).</summary>
public enum ChatFormat
{
    /// <summary>
    /// The official BitNet b1.58 2B4T format: begin-of-text, then <c>Role: content&lt;|eot_id|&gt;</c> per message
    /// with the content trimmed, then <c>Assistant: </c>. Generation stops at <c>&lt;|eot_id|&gt;</c> or
    /// <c>&lt;|end_of_text|&gt;</c>.
    /// </summary>
    BitNetB158,
}

/// <summary>
/// Turns a conversation into prompt token IDs. Control tokens are placed only by the format; message text is encoded
/// as plain text, so text such as <c>&lt;|eot_id|&gt;</c> inside a message cannot end the message or change its role.
/// The format comes from the model's manifest entry, never from the template text in the file, which for the official
/// model differs from the official format (decision 24).
/// </summary>
public sealed class ChatTemplate
{
    private const string BeginOfText = "<|begin_of_text|>";
    private const string EndOfTurn = "<|eot_id|>";
    private const string EndOfText = "<|end_of_text|>";

    private readonly BpeTokenizer _tokenizer;
    private readonly int _beginOfText;
    private readonly int _endOfTurn;

    private ChatTemplate(BpeTokenizer tokenizer, int beginOfText, int endOfTurn, int endOfText)
    {
        _tokenizer = tokenizer;
        _beginOfText = beginOfText;
        _endOfTurn = endOfTurn;
        StopTokens = [endOfTurn, endOfText];
    }

    /// <summary>The format's own stop tokens. <see cref="EndsReply"/> decides when a reply ends.</summary>
    public IReadOnlyList<int> StopTokens { get; }

    /// <summary>
    /// Whether generating this token ends the reply: any control token does, including the stop tokens, so control
    /// markup is never returned as reply text (decision 28).
    /// </summary>
    public bool EndsReply(int token) => _tokenizer.IsControl(token);

    /// <summary>
    /// Builds the template for a tokenizer. <paramref name="manifestFormat"/> is the format named by the model's
    /// manifest entry; null (a file not in the manifest) or a vocabulary without the format's control tokens is MN2004.
    /// </summary>
    public static ChatTemplate Create(BpeTokenizer tokenizer, ChatFormat? manifestFormat)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        if (manifestFormat is not ChatFormat.BitNetB158)
        {
            throw new TokenizerException(
                TokenizerErrorCodes.ChatFormat,
                "the model has no known chat format: it is not in the model manifest, and the template text inside a file is not used. Use the published BitNet b1.58 GGUF file.");
        }

        return new ChatTemplate(tokenizer, Control(tokenizer, BeginOfText), Control(tokenizer, EndOfTurn), Control(tokenizer, EndOfText));
    }

    /// <summary>
    /// Encodes a conversation. With <paramref name="addGenerationPrompt"/>, the prompt ends with the assistant's
    /// header, ready for the model to write the reply.
    /// </summary>
    /// <exception cref="ArgumentException">A message has an unknown role or text with an unpaired surrogate.</exception>
    public IReadOnlyList<int> Encode(IReadOnlyList<ChatTurn> messages, bool addGenerationPrompt = true)
    {
        _ = TryEncode(messages, int.MaxValue, addGenerationPrompt, CancellationToken.None, out IReadOnlyList<int> tokens);
        return tokens;
    }

    /// <summary>
    /// Encodes a conversation with the generation prompt, unless it would take more than <paramref name="maxTokens"/>
    /// tokens: then returns false as soon as that is certain, so an over-long conversation costs little. Checks
    /// <paramref name="cancellationToken"/> between pieces of text.
    /// </summary>
    /// <exception cref="ArgumentException">A message has an unknown role or text with an unpaired surrogate.</exception>
    public bool TryEncode(IReadOnlyList<ChatTurn> messages, int maxTokens, CancellationToken cancellationToken, out IReadOnlyList<int> tokens) =>
        TryEncode(messages, maxTokens, addGenerationPrompt: true, cancellationToken, out tokens);

    private bool TryEncode(IReadOnlyList<ChatTurn> messages, int maxTokens, bool addGenerationPrompt, CancellationToken cancellationToken, out IReadOnlyList<int> tokens)
    {
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentOutOfRangeException.ThrowIfNegative(maxTokens);
        var list = new List<int> { _beginOfText };
        tokens = list;
        foreach (ChatTurn message in messages)
        {
            ArgumentNullException.ThrowIfNull(message, nameof(messages));
            ArgumentNullException.ThrowIfNull(message.Content, nameof(messages));

            // The role header and the content are encoded together, as the official template renders them into one
            // string: splitting them would change how the text at the join is tokenized.
            if (!_tokenizer.TryEncode(RoleName(message.Role) + ": " + Trim(message.Content), list, maxTokens, cancellationToken))
            {
                return false;
            }

            list.Add(_endOfTurn);
        }

        if (addGenerationPrompt && !_tokenizer.TryEncode("Assistant: ", list, maxTokens, cancellationToken))
        {
            return false;
        }

        return list.Count <= maxTokens;
    }

    private static string RoleName(ChatTurnRole role) => role switch
    {
        ChatTurnRole.System => "System",
        ChatTurnRole.User => "User",
        ChatTurnRole.Assistant => "Assistant",
        _ => throw new ArgumentException($"Unknown chat role {(int)role}.", nameof(role)),
    };

    // The official template trims with Python's str.strip, whose whitespace also includes the four separators
    // U+001C to U+001F, which .NET does not count as whitespace.
    private static string Trim(string text)
    {
        int start = 0, end = text.Length;
        while (start < end && IsPythonSpace(text[start]))
        {
            start++;
        }

        while (end > start && IsPythonSpace(text[end - 1]))
        {
            end--;
        }

        return text[start..end];
    }

    private static bool IsPythonSpace(char c) => char.IsWhiteSpace(c) || c is >= '\x1c' and <= '\x1f';

    private static int Control(BpeTokenizer tokenizer, string text) =>
        tokenizer.FindControlToken(text) ?? throw new TokenizerException(
            TokenizerErrorCodes.ChatFormat,
            $"the vocabulary has no control token {text}, which the chat format needs. The file is not the published model.");
}

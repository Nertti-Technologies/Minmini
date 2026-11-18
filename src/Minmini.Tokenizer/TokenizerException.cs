namespace Minmini.Tokenizer;

/// <summary>Stable error codes for tokenizer problems (MN2xxx). Codes never change meaning once released.</summary>
public static class TokenizerErrorCodes
{
    /// <summary>The file's tokenizer family is not byte-level BPE.</summary>
    public const string UnsupportedModel = "MN2001";

    /// <summary>The pre-tokenizer is missing, unknown, or disagrees with the model's manifest entry.</summary>
    public const string PreTokenizer = "MN2002";

    /// <summary>The vocabulary or merges cannot form a working tokenizer.</summary>
    public const string Vocabulary = "MN2003";

    /// <summary>The model has no known chat format, or its vocabulary lacks the format's control tokens.</summary>
    public const string ChatFormat = "MN2004";
}

/// <summary>
/// A model's tokenizer could not be built. <see cref="Code"/> is stable across releases; the message names what is
/// wrong and what to do. It never contains prompt text.
/// </summary>
public sealed class TokenizerException : Exception
{
    /// <summary>Creates the exception with a stable code from <see cref="TokenizerErrorCodes"/>.</summary>
    public TokenizerException(string code, string message)
        : base(message)
    {
        Code = code;
    }

    /// <summary>The stable error code, for example <c>MN2001</c>.</summary>
    public string Code { get; }

    /// <inheritdoc />
    public override string ToString() => $"error {Code}: {base.ToString()}";
}

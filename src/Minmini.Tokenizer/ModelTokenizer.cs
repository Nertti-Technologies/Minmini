namespace Minmini.Tokenizer;

/// <summary>
/// Converts between text and token IDs for one model; get it from <c>TernaryModel.Tokenizer</c>. Safe to use from
/// several threads. Only Minmini creates tokenizers (decisions 35, 44), so members can be added in later versions
/// without breaking callers.
/// </summary>
public abstract class ModelTokenizer
{
    // Only Minmini's own assemblies can derive from it.
    private protected ModelTokenizer()
    {
    }

    /// <summary>Number of token IDs; valid IDs run from 0 to one less than this.</summary>
    public abstract int VocabularySize { get; }

    /// <summary>ID of the begin-of-sequence token.</summary>
    public abstract int BeginOfSequenceId { get; }

    /// <summary>ID of the end-of-sequence token.</summary>
    public abstract int EndOfSequenceId { get; }

    /// <summary>
    /// Encodes plain text. Text that looks like a special token, such as <c>&lt;|begin_of_text|&gt;</c>, is encoded as
    /// ordinary characters and never produces a control token. No begin-of-sequence token is added.
    /// </summary>
    /// <exception cref="ArgumentException">The text is not well-formed UTF-16 (it contains an unpaired surrogate).</exception>
    public abstract IReadOnlyList<int> Encode(string text);

    /// <summary>
    /// Decodes token IDs to text. Control tokens decode to their own text. Byte sequences that are not valid UTF-8,
    /// such as a character cut in half at the end of the span, decode to U+FFFD.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">An ID is outside the vocabulary.</exception>
    public abstract string Decode(ReadOnlySpan<int> tokens);

    /// <summary>Creates a decoder that turns a stream of token IDs into text as whole characters.</summary>
    public abstract TokenStreamDecoder CreateStreamDecoder();
}

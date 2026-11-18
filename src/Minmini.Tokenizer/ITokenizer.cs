namespace Minmini.Tokenizer;

/// <summary>Converts between text and token IDs for one model. Implementations are safe to use from several threads.</summary>
public interface ITokenizer
{
    /// <summary>Number of token IDs; valid IDs run from 0 to one less than this.</summary>
    int VocabularySize { get; }

    /// <summary>ID of the begin-of-sequence token.</summary>
    int BeginOfSequenceId { get; }

    /// <summary>ID of the end-of-sequence token.</summary>
    int EndOfSequenceId { get; }

    /// <summary>
    /// Encodes plain text. Text that looks like a special token, such as <c>&lt;|begin_of_text|&gt;</c>, is encoded as
    /// ordinary characters and never produces a control token. No begin-of-sequence token is added.
    /// </summary>
    /// <exception cref="ArgumentException">The text is not well-formed UTF-16 (it contains an unpaired surrogate).</exception>
    IReadOnlyList<int> Encode(string text);

    /// <summary>
    /// Decodes token IDs to text. Control tokens decode to their own text. Byte sequences that are not valid UTF-8,
    /// such as a character cut in half at the end of the span, decode to U+FFFD.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">An ID is outside the vocabulary.</exception>
    string Decode(ReadOnlySpan<int> tokens);

    /// <summary>Creates a decoder that turns a stream of token IDs into text as whole characters.</summary>
    TokenStreamDecoder CreateStreamDecoder();
}

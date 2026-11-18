using System.Text;

namespace Minmini.Tokenizer;

/// <summary>
/// Turns a stream of token IDs into text as it arrives. A character whose UTF-8 bytes span several tokens is
/// returned once its last byte arrives, so callers never see half a character. Not thread-safe: one per stream.
/// </summary>
public sealed class TokenStreamDecoder
{
    private readonly BpeTokenizer _tokenizer;
    private readonly Decoder _utf8 = Encoding.UTF8.GetDecoder();
    private readonly List<byte> _bytes = [];
    private char[] _chars = new char[64];

    internal TokenStreamDecoder(BpeTokenizer tokenizer) => _tokenizer = tokenizer;

    /// <summary>Adds one token; returns the text it completes, possibly empty.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The ID is outside the vocabulary.</exception>
    public string Append(int token)
    {
        _bytes.Clear();
        _tokenizer.AppendBytes(token, _bytes);
        return Decode(flush: false);
    }

    /// <summary>
    /// Ends the stream: returns U+FFFD for bytes of a character that never completed, else an empty string.
    /// </summary>
    public string Flush()
    {
        _bytes.Clear();
        return Decode(flush: true);
    }

    private string Decode(bool flush)
    {
        ReadOnlySpan<byte> bytes = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_bytes);
        int needed = _utf8.GetCharCount(bytes, flush);
        if (_chars.Length < needed)
        {
            _chars = new char[needed];
        }

        int written = _utf8.GetChars(bytes, _chars, flush);
        return new string(_chars, 0, written);
    }
}

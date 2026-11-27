using System.Buffers;
using System.Globalization;
using System.Text;

namespace Minmini.Tokenizer;

/// <summary>
/// The LLaMA 3 pre-tokenizer: splits text into the pieces that byte-pair encoding then works on. The rule is the
/// regular expression
/// <code>(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+</code>
/// evaluated as an ordered alternation at each position. It is hand-written over Unicode scalar values rather than run
/// through <see cref="System.Text.RegularExpressions.Regex"/>, whose classes match single UTF-16 units: a character
/// outside the Basic Multilingual Plane would split differently from the official tokenizer. It also runs in linear
/// time on any input.
/// </summary>
internal static class Llama3Splitter
{
    private enum Kind : byte
    {
        Letter,
        Number,
        Newline,
        Space,
        Other,
    }

    /// <summary>Appends the pieces of <paramref name="text"/> as (start, length) in UTF-16 units.</summary>
    /// <exception cref="ArgumentException">The text holds an unpaired surrogate.</exception>
    public static void Split(string text, List<(int Start, int Length)> pieces)
    {
        int count = 0;
        int[] starts = new int[text.Length + 1];
        Kind[] kinds = new Kind[text.Length];
        int[] values = new int[text.Length];
        for (int offset = 0; offset < text.Length;)
        {
            if (Rune.DecodeFromUtf16(text.AsSpan(offset), out Rune rune, out int used) != OperationStatus.Done)
            {
                throw new UnsupportedContentException($"The text holds an unpaired surrogate at index {offset}.", nameof(text));
            }

            starts[count] = offset;
            kinds[count] = Classify(rune);
            values[count] = rune.Value;
            count++;
            offset += used;
        }

        starts[count] = text.Length;
        for (int i = 0; i < count;)
        {
            int end = Match(kinds, values, i, count);
            pieces.Add((starts[i], starts[end] - starts[i]));
            i = end;
        }
    }

    // Returns the end (exclusive, in runes) of the piece starting at i. Every rune is a letter, number, whitespace or
    // other, so one of the alternatives always matches at least one rune.
    private static int Match(Kind[] k, int[] v, int i, int n)
    {
        // 's 't 're 've 'm 'll 'd, ASCII case-insensitive.
        if (v[i] == '\'' && i + 1 < n)
        {
            int a = Lower(v[i + 1]);
            if (a is 's' or 't' or 'm' or 'd')
            {
                return i + 2;
            }

            if (i + 2 < n)
            {
                int b = Lower(v[i + 2]);
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))
                {
                    return i + 3;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if (k[i] == Kind.Letter)
        {
            return Run(k, i, n, Kind.Letter);
        }

        if (k[i] is Kind.Space or Kind.Other && i + 1 < n && k[i + 1] == Kind.Letter)
        {
            return Run(k, i + 1, n, Kind.Letter);
        }

        // \p{N}{1,3}
        if (k[i] == Kind.Number)
        {
            int end = i + 1;
            while (end < n && end < i + 3 && k[end] == Kind.Number)
            {
                end++;
            }

            return end;
        }

        // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        int other = v[i] == ' ' && i + 1 < n && k[i + 1] == Kind.Other ? i + 1 : i;
        if (k[other] == Kind.Other)
        {
            int end = Run(k, other, n, Kind.Other);
            while (end < n && IsCrOrLf(v[end]))
            {
                end++;
            }

            return end;
        }

        // Whitespace from here on. \s*[\r\n]+ ends just after the last CR or LF in the run.
        int spaceEnd = i;
        while (spaceEnd < n && k[spaceEnd] is Kind.Space or Kind.Newline)
        {
            spaceEnd++;
        }

        for (int j = spaceEnd - 1; j >= i; j--)
        {
            if (IsCrOrLf(v[j]))
            {
                return j + 1;
            }
        }

        // \s+(?!\S): the whole run at the end of the text, else all but its last rune; then \s+ for a single one.
        if (spaceEnd == n || spaceEnd - 1 == i)
        {
            return spaceEnd;
        }

        return spaceEnd - 1;
    }

    private static int Run(Kind[] k, int i, int n, Kind kind)
    {
        while (i < n && k[i] == kind)
        {
            i++;
        }

        return i;
    }

    private static Kind Classify(Rune rune)
    {
        if (Rune.IsWhiteSpace(rune))
        {
            // Only CR and LF count as line breaks in the rule; other breaks (U+0085, U+2028) are plain whitespace.
            return rune.Value is '\r' or '\n' ? Kind.Newline : Kind.Space;
        }

        return Rune.GetUnicodeCategory(rune) switch
        {
            UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter or UnicodeCategory.TitlecaseLetter
                or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter => Kind.Letter,
            UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber => Kind.Number,
            _ => Kind.Other,
        };
    }

    private static bool IsCrOrLf(int value) => value is '\r' or '\n';

    private static int Lower(int value) => value is >= 'A' and <= 'Z' ? value + 32 : value;
}

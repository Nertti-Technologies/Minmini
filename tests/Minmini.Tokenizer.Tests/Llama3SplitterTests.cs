using Xunit;

namespace Minmini.Tokenizer.Tests;

public sealed class Llama3SplitterTests
{
    private static string[] Split(string text)
    {
        var pieces = new List<(int Start, int Length)>();
        Llama3Splitter.Split(text, pieces);
        return [.. pieces.Select(p => text.Substring(p.Start, p.Length))];
    }

    [Theory]
    [InlineData("Hello world", new[] { "Hello", " world" })]
    [InlineData("It's I'LL we've", new[] { "It", "'s", " I", "'LL", " we", "'ve" })]
    [InlineData("'x", new[] { "'x" })]
    [InlineData("12345", new[] { "123", "45" })]
    [InlineData("a 1", new[] { "a", " ", "1" })]
    [InlineData("x !!?\n\ny", new[] { "x", " !!?\n\n", "y" })]
    [InlineData("a  b", new[] { "a", " ", " b" })]
    [InlineData("a \n \n  b", new[] { "a", " \n \n", " ", " b" })]
    [InlineData("end   ", new[] { "end", "   " })]
    [InlineData("\tx", new[] { "\tx" })]
    [InlineData("\r\nx", new[] { "\r\n", "x" })]
    public void Splits_as_the_pattern_does(string text, string[] expected) =>
        Assert.Equal(expected, Split(text));

    // Characters outside the Basic Multilingual Plane are single code points: a letter joins its word, and an emoji
    // can lead a word as the one optional non-letter, while a run of them is one symbol piece.
    [Theory]
    [InlineData("a𝐀b", new[] { "a𝐀b" })]
    [InlineData("😀abc", new[] { "😀abc" })]
    [InlineData("😀😀abc", new[] { "😀😀", "abc" })]
    public void Treats_supplementary_characters_as_one_code_point(string text, string[] expected) =>
        Assert.Equal(expected, Split(text));

    [Fact]
    public void Pieces_cover_the_text_exactly()
    {
        var random = new Random(3);
        string[] pool = ["a", "b", " ", "Z", "9", "\t", "\n", "\r", ".", "'", "\u00e9", "\U0001F600", "\U0001D400", "\u4e2d", "\u00a0", "\u2028"];
        for (int run = 0; run < 500; run++)
        {
            string text = string.Concat(Enumerable.Range(0, random.Next(60)).Select(_ => pool[random.Next(pool.Length)]));
            Assert.Equal(text, string.Concat(Split(text)));
        }
    }

    // Attribute strings cannot carry an unpaired surrogate (they are stored as UTF-8), so these are built in code.
    public static TheoryData<string> UnpairedSurrogates() => ["a" + (char)0xD800 + "b", ((char)0xDC00).ToString(), "x" + (char)0xD83D];

    [Theory]
    [MemberData(nameof(UnpairedSurrogates))]
    public void Unpaired_surrogate_is_rejected(string text) =>
        Assert.Throws<UnsupportedContentException>(() => Split(text));
}

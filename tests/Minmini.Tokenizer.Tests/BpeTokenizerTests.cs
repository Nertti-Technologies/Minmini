using Minmini.Gguf;
using Xunit;

namespace Minmini.Tokenizer.Tests;

/// <summary>Byte-pair encoding on small synthetic vocabularies: 256 byte tokens, then the tokens a test adds.</summary>
public sealed class BpeTokenizerTests
{
    private static readonly string[] s_bytes = [.. Enumerable.Range(0, 256).Select(b => ByteLevel.ToChar((byte)b).ToString())];

    private static TokenizerMetadata Metadata(string[] extra, string[] merges, TokenType[]? extraTypes = null, string model = "gpt2", string? pre = null)
    {
        string[] tokens = [.. s_bytes, .. extra];
        TokenType[] types = [.. s_bytes.Select(_ => TokenType.Normal), .. extraTypes ?? extra.Select(_ => TokenType.Normal)];
        return new TokenizerMetadata(model, pre, tokens, types, merges, 0, 1, true, null);
    }

    private static BpeTokenizer Build(string[] extra, string[] merges, TokenType[]? extraTypes = null) =>
        BpeTokenizer.Create(Metadata(extra, merges, extraTypes), PreTokenizer.Llama3);

    private static int Byte(char c) => c;

    [Fact]
    public void Without_merges_each_byte_is_a_token() =>
        Assert.Equal([Byte('a'), Byte('b'), Byte('c')], Build([], []).Encode("abc"));

    [Fact]
    public void Merges_apply_in_rank_order()
    {
        // Ranks: "b c" first, so "abc" becomes a + bc, although "a b" also exists.
        BpeTokenizer tokenizer = Build(["bc", "ab"], ["b c", "a b"]);
        Assert.Equal([Byte('a'), 256], tokenizer.Encode("abc"));
    }

    [Fact]
    public void Equal_pairs_merge_leftmost_first()
    {
        // "aaa": the pair at position 0 merges first, leaving aa + a.
        BpeTokenizer tokenizer = Build(["aa"], ["a a"]);
        Assert.Equal([256, Byte('a')], tokenizer.Encode("aaa"));
        Assert.Equal([256, 256], tokenizer.Encode("aaaa"));
    }

    [Fact]
    public void A_piece_in_the_vocabulary_is_one_token_even_without_a_merge_path()
    {
        // No merges at all, yet "xyz" is a token: the official tokenizer looks the whole piece up first.
        Assert.Equal([256], Build(["xyz"], []).Encode("xyz"));
    }

    [Fact]
    public void Spaces_and_non_ascii_use_the_byte_level_alphabet()
    {
        string spaceA = ByteLevel.ToChar((byte)' ').ToString() + "a";
        BpeTokenizer tokenizer = Build([spaceA], []);
        Assert.Equal([Byte('b'), 256], tokenizer.Encode("b a"));
        Assert.Equal([0xC3, 0xA9], tokenizer.Encode("é").Select(id => id).ToArray());
    }

    [Fact]
    public void Control_token_text_is_encoded_as_plain_text()
    {
        BpeTokenizer tokenizer = Build(["<|eot_id|>"], [], [TokenType.Control]);
        IReadOnlyList<int> ids = tokenizer.Encode("<|eot_id|>");
        Assert.DoesNotContain(256, ids);
        Assert.Equal("<|eot_id|>", tokenizer.Decode([.. ids]));
    }

    [Fact]
    public void Control_tokens_decode_to_their_text() =>
        Assert.Equal("a<|eot_id|>", Build(["<|eot_id|>"], [], [TokenType.Control]).Decode([Byte('a'), 256]));

    [Fact]
    public void Round_trips_any_text()
    {
        BpeTokenizer tokenizer = Build(["he", "ll", "hell", "llo"], ["h e", "l l", "he ll", "ll o"]);
        foreach (string text in (string[])["hello", "", "  x\n\ny", "中文 😀 𝐀", "a'S 'll"])
        {
            Assert.Equal(text, tokenizer.Decode([.. tokenizer.Encode(text)]));
        }
    }

    [Fact]
    public void A_cut_character_decodes_to_the_replacement_character() =>
        Assert.Equal("�", Build([], []).Decode([0xE4, 0xB8]));

    [Fact]
    public void Decode_rejects_ids_outside_the_vocabulary()
    {
        BpeTokenizer tokenizer = Build([], []);
        Assert.Throws<ArgumentOutOfRangeException>(() => tokenizer.Decode([256]));
        Assert.Throws<ArgumentOutOfRangeException>(() => tokenizer.Decode([-1]));
    }

    [Fact]
    public void A_long_piece_finishes()
    {
        BpeTokenizer tokenizer = Build(["aa", "aaaa"], ["a a", "aa aa"]);
        Assert.Equal(25_000, tokenizer.Encode(new string('a', 100_000)).Count);
    }

    [Fact]
    public void Other_tokenizer_family_is_mn2001() =>
        Assert.Equal(TokenizerErrorCodes.UnsupportedModel, Assert.Throws<TokenizerException>(() => BpeTokenizer.Create(Metadata([], [], model: "llama"), PreTokenizer.Llama3)).Code);

    // Decision 18: the file's key when present and known, else the manifest; nothing else is accepted.
    [Fact]
    public void Missing_pre_tokenizer_and_no_manifest_is_mn2002() =>
        Assert.Equal(TokenizerErrorCodes.PreTokenizer, Assert.Throws<TokenizerException>(() => BpeTokenizer.Create(Metadata([], []), null)).Code);

    [Fact]
    public void Unknown_pre_tokenizer_is_mn2002_even_with_a_manifest() =>
        Assert.Equal(TokenizerErrorCodes.PreTokenizer, Assert.Throws<TokenizerException>(() => BpeTokenizer.Create(Metadata([], [], pre: "other"), PreTokenizer.Llama3)).Code);

    [Fact]
    public void Known_pre_tokenizer_without_a_manifest_is_accepted() =>
        Assert.Equal(3, BpeTokenizer.Create(Metadata([], [], pre: "llama-bpe"), null).Encode("abc").Count);

    public static TheoryData<string[], string[]> BadVocabularies() => new()
    {
        { ["a一"], [] },        // character outside the byte-level alphabet
        { ["a"], [] },              // repeats the byte token for 'a'
        { [], ["a"] },              // merge without a space
        { [], ["a b c"] },          // merge with two spaces
        { [], ["a "] },             // merge with an empty side
        { [], ["a b"] },            // merge result "ab" not in the vocabulary
    };

    [Theory]
    [MemberData(nameof(BadVocabularies))]
    public void Unusable_vocabulary_is_mn2003(string[] extra, string[] merges) =>
        Assert.Equal(TokenizerErrorCodes.Vocabulary, Assert.Throws<TokenizerException>(() => Build(extra, merges)).Code);

    [Fact]
    public void Missing_byte_token_is_mn2003()
    {
        string[] tokens = [.. s_bytes];
        tokens[65] = "<|special|>";
        TokenType[] types = [.. tokens.Select((_, i) => i == 65 ? TokenType.Control : TokenType.Normal)];
        var metadata = new TokenizerMetadata("gpt2", null, tokens, types, [], 0, 1, true, null);
        Assert.Equal(TokenizerErrorCodes.Vocabulary, Assert.Throws<TokenizerException>(() => BpeTokenizer.Create(metadata, PreTokenizer.Llama3)).Code);
    }
}

public sealed class TokenStreamDecoderTests
{
    private static readonly BpeTokenizer s_tokenizer = BpeTokenizer.Create(
        new TokenizerMetadata(
            "gpt2",
            null,
            [.. Enumerable.Range(0, 256).Select(b => ByteLevel.ToChar((byte)b).ToString()), "<|eot_id|>"],
            [.. Enumerable.Repeat(TokenType.Normal, 256), TokenType.Control],
            [],
            0,
            1,
            true,
            null),
        PreTokenizer.Llama3);

    [Fact]
    public void A_character_split_across_tokens_appears_once_complete()
    {
        TokenStreamDecoder decoder = s_tokenizer.CreateStreamDecoder();
        int[] bytes = [.. "😀"u8.ToArray().Select(b => (int)b)];
        Assert.Equal(["", "", "", "😀"], bytes.Select(decoder.Append).ToArray());
        Assert.Equal("", decoder.Flush());
    }

    [Fact]
    public void Streamed_text_equals_decoded_text()
    {
        TokenStreamDecoder decoder = s_tokenizer.CreateStreamDecoder();
        IReadOnlyList<int> ids = s_tokenizer.Encode("héllo 中文 😀 end");
        Assert.Equal("héllo 中文 😀 end", string.Concat(ids.Select(decoder.Append)) + decoder.Flush());
    }

    [Fact]
    public void An_unfinished_character_flushes_as_the_replacement_character()
    {
        TokenStreamDecoder decoder = s_tokenizer.CreateStreamDecoder();
        Assert.Equal("a", decoder.Append('a') + decoder.Append(0xE4));
        Assert.Equal("�", decoder.Flush());
    }

    [Fact]
    public void Control_tokens_stream_as_their_text() =>
        Assert.Equal("<|eot_id|>", s_tokenizer.CreateStreamDecoder().Append(256));
}

using Minmini.Testing;
using Xunit;

namespace Minmini.Gguf.Tests;

public sealed class TokenizerMetadataTests
{
    private static readonly string[] s_eight = ["a", "b", "c", "d", "e", "f", "g", "h"];

    // The tiny model without its tokenizer keys, so each test adds its own.
    private static GgufBuilder Bare() => GgufBuilder.TinyBitNet()
        .Without("tokenizer.ggml.model").Without("tokenizer.ggml.tokens").Without("tokenizer.ggml.token_type")
        .Without("tokenizer.ggml.merges").Without("tokenizer.ggml.bos_token_id").Without("tokenizer.ggml.eos_token_id");

    private static TokenizerMetadata Read(GgufBuilder builder) => ModelFile.Validate(new MemoryStream(builder.Build())).Tokenizer;

    private static ModelFileException Rejects(GgufBuilder builder)
    {
        ModelFileException ex = Assert.Throws<ModelFileException>(() => Read(builder));
        Assert.Equal(ModelFileErrorCodes.Metadata, ex.Code);
        return ex;
    }

    [Fact]
    public void Reads_the_tokenizer_section()
    {
        TokenizerMetadata t = Read(Bare().AddTokenizer(s_eight, ["a b"], bos: 2, eos: 3, types: [1, 1, 3, 3, 1, 1, 6, 4], pre: "llama-bpe")
            .AddBoolByte("tokenizer.ggml.add_bos_token", 1).AddString("tokenizer.chat_template", "{{ x }}"));
        Assert.Equal("gpt2", t.Model);
        Assert.Equal("llama-bpe", t.PreTokenizer);
        Assert.Equal(s_eight, t.Tokens);
        Assert.Equal([TokenType.Normal, TokenType.Normal, TokenType.Control, TokenType.Control, TokenType.Normal, TokenType.Normal, TokenType.Byte, TokenType.UserDefined], t.TokenTypes);
        Assert.Equal(["a b"], t.Merges);
        Assert.Equal((2, 3), (t.BeginOfSequenceId, t.EndOfSequenceId));
        Assert.True(t.AddBeginOfSequence);
        Assert.Equal("{{ x }}", t.ChatTemplate);
    }

    [Fact]
    public void Optional_keys_may_be_absent()
    {
        TokenizerMetadata t = Read(Bare().AddTokenizer(s_eight, [], bos: 0, eos: 1));
        Assert.Null(t.PreTokenizer);
        Assert.Null(t.AddBeginOfSequence);
        Assert.Null(t.ChatTemplate);
    }

    [Theory]
    [InlineData("tokenizer.ggml.model")]
    [InlineData("tokenizer.ggml.tokens")]
    [InlineData("tokenizer.ggml.token_type")]
    [InlineData("tokenizer.ggml.merges")]
    [InlineData("tokenizer.ggml.bos_token_id")]
    [InlineData("tokenizer.ggml.eos_token_id")]
    public void Missing_key(string key) =>
        Assert.Contains(key, Rejects(GgufBuilder.TinyBitNet().Without(key)).Message, StringComparison.Ordinal);

    [Fact]
    public void Token_count_must_equal_the_vocabulary_size() =>
        Rejects(Bare().AddTokenizer([.. s_eight, "i"], [], bos: 0, eos: 1));

    [Fact]
    public void Token_type_count_must_equal_the_token_count() =>
        Rejects(Bare().AddTokenizer(s_eight, [], bos: 0, eos: 1, types: [1, 1, 1]));

    [Fact]
    public void Token_type_out_of_range() =>
        Rejects(Bare().AddTokenizer(s_eight, [], bos: 0, eos: 1, types: [1, 1, 1, 1, 1, 1, 1, 7]));

    [Fact]
    public void Begin_of_sequence_id_out_of_range() =>
        Rejects(Bare().AddTokenizer(s_eight, [], bos: 8, eos: 1));

    [Fact]
    public void Tokens_of_the_wrong_element_type() =>
        Assert.Contains("ARRAY of STRING", Rejects(Bare().AddTokenizer(s_eight, [], bos: 0, eos: 1).Without("tokenizer.ggml.tokens").AddUInt32Array("tokenizer.ggml.tokens", 1, 2, 3, 4, 5, 6, 7, 8)).Message, StringComparison.Ordinal);

    [Fact]
    public void Model_file_exposes_the_tokenizer()
    {
        string path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, GgufBuilder.TinyBitNet().Build());
        try
        {
            using IModelFile model = ModelFile.Open(path);
            Assert.Equal(8, model.Tokenizer.Tokens.Count);
        }
        finally
        {
            File.Delete(path);
        }
    }
}

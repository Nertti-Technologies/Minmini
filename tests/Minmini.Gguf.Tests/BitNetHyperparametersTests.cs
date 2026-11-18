using Minmini.Testing;
using Xunit;

namespace Minmini.Gguf.Tests;

public sealed class BitNetHyperparametersTests
{
    private const string P = "bitnet-b1.58.";

    private static BitNetHyperparameters From(GgufBuilder builder) =>
        BitNetHyperparameters.FromMetadata(GgufHeaderReader.Read(new MemoryStream(builder.Build())).Metadata);

    private static ModelFileException Rejects(GgufBuilder builder, string code)
    {
        ModelFileException ex = Assert.Throws<ModelFileException>(() => From(builder));
        Assert.Equal(code, ex.Code);
        return ex;
    }

    [Fact]
    public void Reads_the_official_model() =>
        Assert.Equal(
            new BitNetHyperparameters(128_256, 4_096, 2_560, 30, 6_912, 20, 5, 128, 500_000f, 1e-5f),
            From(GgufBuilder.BitNet()));

    // Security review H1: one block's keys for the whole context must fit in one array.
    [Fact]
    public void Context_times_key_value_width_beyond_an_array_is_rejected()
    {
        ModelFileException ex = Rejects(
            GgufBuilder.BitNet()
                .Without(P + "context_length").AddUInt32(P + "context_length", 1u << 20)
                .Without(P + "attention.head_count_kv").AddUInt32(P + "attention.head_count_kv", 20),
            ModelFileErrorCodes.Metadata);
        Assert.Contains("context_length", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Context_at_the_cap_with_the_official_widths_is_accepted() =>
        Assert.Equal(1 << 20, From(GgufBuilder.BitNet().Without(P + "context_length").AddUInt32(P + "context_length", 1u << 20)).ContextLength);

    // V15
    [Fact]
    public void Other_architecture_is_rejected_without_quoting_it()
    {
        const string Value = "do-not-echo-this-value";
        ModelFileException ex = Rejects(
            GgufBuilder.BitNet().Without("general.architecture").AddString("general.architecture", Value),
            ModelFileErrorCodes.UnsupportedArchitecture);
        Assert.DoesNotContain(Value, ex.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void Missing_architecture() =>
        Rejects(GgufBuilder.BitNet().Without("general.architecture"), ModelFileErrorCodes.Metadata);

    [Theory]
    [InlineData("vocab_size")]
    [InlineData("context_length")]
    [InlineData("embedding_length")]
    [InlineData("block_count")]
    [InlineData("feed_forward_length")]
    [InlineData("attention.head_count")]
    [InlineData("attention.head_count_kv")]
    [InlineData("rope.dimension_count")]
    [InlineData("rope.freq_base")]
    [InlineData("attention.layer_norm_rms_epsilon")]
    public void Missing_required_key(string name)
    {
        ModelFileException ex = Rejects(GgufBuilder.BitNet().Without(P + name), ModelFileErrorCodes.Metadata);
        Assert.Contains(P + name, ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Count_of_the_wrong_type() =>
        Rejects(GgufBuilder.BitNet().Without(P + "vocab_size").AddUInt64(P + "vocab_size", 128_256), ModelFileErrorCodes.Metadata);

    [Theory]
    [InlineData("vocab_size", 0u)]
    [InlineData("vocab_size", (1u << 20) + 1)]
    [InlineData("block_count", 0u)]
    [InlineData("embedding_length", (1u << 16) + 1)]
    [InlineData("attention.head_count", 7u)]
    [InlineData("attention.head_count_kv", 3u)]
    [InlineData("attention.head_count_kv", 40u)]
    [InlineData("rope.dimension_count", 129u)]
    [InlineData("rope.dimension_count", 127u)]
    public void Count_out_of_range(string name, uint value) =>
        Rejects(GgufBuilder.BitNet().Without(P + name).AddUInt32(P + name, value), ModelFileErrorCodes.Metadata);

    [Theory]
    [InlineData("rope.freq_base", float.NaN)]
    [InlineData("rope.freq_base", 1f)]
    [InlineData("rope.freq_base", float.PositiveInfinity)]
    [InlineData("attention.layer_norm_rms_epsilon", 0f)]
    [InlineData("attention.layer_norm_rms_epsilon", 1f)]
    [InlineData("attention.layer_norm_rms_epsilon", float.NaN)]
    public void Float_out_of_range(string name, float value) =>
        Rejects(GgufBuilder.BitNet().Without(P + name).AddFloat32(P + name, value), ModelFileErrorCodes.Metadata);
}

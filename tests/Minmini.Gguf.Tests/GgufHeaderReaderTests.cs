using Minmini.Testing;
using Xunit;

namespace Minmini.Gguf.Tests;

public sealed class GgufHeaderReaderTests
{
    private static GgufHeader Read(byte[] bytes) => GgufHeaderReader.Read(new MemoryStream(bytes));

    private static ModelFileException Rejects(byte[] bytes, string code)
    {
        ModelFileException ex = Assert.Throws<ModelFileException>(() => Read(bytes));
        Assert.Equal(code, ex.Code);
        return ex;
    }

    private static ModelFileException Rejects(GgufBuilder builder, string code) => Rejects(builder.Build(), code);

    [Fact]
    public void Reads_the_official_header_shape()
    {
        byte[] bytes = new GgufBuilder { TensorCount = 332 }
            .AddString("general.architecture", "bitnet-b1.58")
            .AddStringArray("tokenizer.ggml.tokens", "a", "é", "<|begin_of_text|>")
            .AddUInt32Array("tokenizer.ggml.token_type", 1, 1, 3)
            .AddBoolByte("tokenizer.ggml.add_bos_token", 1)
            .Build();

        GgufHeader header = Read(bytes);

        Assert.Equal(3u, header.Version);
        Assert.Equal(332, header.TensorCount);
        Assert.Equal(32u, header.Alignment);
        Assert.Equal(bytes.Length, header.TensorDirectoryOffset);
        Assert.Equal("bitnet-b1.58", header.Metadata.GetString("general.architecture"));
        Assert.Equal(["a", "é", "<|begin_of_text|>"], (string[])header.Metadata.Values["tokenizer.ggml.tokens"].Value);
        Assert.Equal([1u, 1u, 3u], (uint[])header.Metadata.Values["tokenizer.ggml.token_type"].Value);
        Assert.Equal(true, header.Metadata.Values["tokenizer.ggml.add_bos_token"].Value);
    }

    [Fact]
    public void Reads_every_scalar_type()
    {
        GgufHeader header = Read(new GgufBuilder()
            .Add("t.u8", GgufBuilder.TypeUInt8, w => w.Write((byte)200))
            .Add("t.i8", GgufBuilder.TypeInt8, w => w.Write((sbyte)-5))
            .Add("t.u16", GgufBuilder.TypeUInt16, w => w.Write((ushort)60_000))
            .Add("t.i16", GgufBuilder.TypeInt16, w => w.Write((short)-30_000))
            .Add("t.u32", GgufBuilder.TypeUInt32, w => w.Write(4_000_000_000u))
            .Add("t.i32", GgufBuilder.TypeInt32, w => w.Write(-2_000_000_000))
            .Add("t.f32", GgufBuilder.TypeFloat32, w => w.Write(1.5f))
            .Add("t.u64", GgufBuilder.TypeUInt64, w => w.Write(ulong.MaxValue))
            .Add("t.i64", GgufBuilder.TypeInt64, w => w.Write(long.MinValue))
            .Add("t.f64", GgufBuilder.TypeFloat64, w => w.Write(-2.25))
            .Build());

        IReadOnlyDictionary<string, GgufValue> v = header.Metadata.Values;
        Assert.Equal((byte)200, v["t.u8"].Value);
        Assert.Equal((sbyte)-5, v["t.i8"].Value);
        Assert.Equal((ushort)60_000, v["t.u16"].Value);
        Assert.Equal((short)-30_000, v["t.i16"].Value);
        Assert.Equal(4_000_000_000u, v["t.u32"].Value);
        Assert.Equal(-2_000_000_000, v["t.i32"].Value);
        Assert.Equal(1.5f, v["t.f32"].Value);
        Assert.Equal(ulong.MaxValue, v["t.u64"].Value);
        Assert.Equal(long.MinValue, v["t.i64"].Value);
        Assert.Equal(-2.25, v["t.f64"].Value);
    }

    [Fact]
    public void Alignment_is_read_when_present() =>
        Assert.Equal(64u, Read(new GgufBuilder().AddUInt32("general.alignment", 64).Build()).Alignment);

    [Theory]
    [InlineData(0u)]
    [InlineData(4u)]
    [InlineData(12u)]
    [InlineData(1u << 17)]
    public void Alignment_must_be_a_power_of_two_from_8(uint alignment) =>
        Rejects(new GgufBuilder().AddUInt32("general.alignment", alignment), ModelFileErrorCodes.Metadata);

    [Fact]
    public void Alignment_of_the_wrong_type_is_rejected() =>
        Rejects(new GgufBuilder().AddUInt64("general.alignment", 32), ModelFileErrorCodes.Metadata);

    // V1, V2
    [Fact]
    public void Too_short_for_a_header() =>
        Rejects(new byte[23], ModelFileErrorCodes.NotGguf);

    [Fact]
    public void Wrong_magic() =>
        Rejects(new GgufBuilder { Magic = 0x46554748 }, ModelFileErrorCodes.NotGguf);

    [Fact]
    public void Other_version() =>
        Rejects(new GgufBuilder { Version = 2 }, ModelFileErrorCodes.UnsupportedVersion);

    [Fact]
    public void Big_endian_file_is_named_as_such() =>
        Assert.Contains("big-endian", Rejects(new GgufBuilder { Version = 0x03000000 }, ModelFileErrorCodes.UnsupportedVersion).Message, StringComparison.Ordinal);

    // V3, V4
    [Fact]
    public void Tensor_count_above_cap() =>
        Rejects(new GgufBuilder { TensorCount = 4_097 }, ModelFileErrorCodes.LimitExceeded);

    [Fact]
    public void Metadata_count_above_cap() =>
        Rejects(new GgufBuilder { MetadataCountOverride = 1_025 }, ModelFileErrorCodes.LimitExceeded);

    // Code review m8: each cap is accepted at its limit, not only rejected above it.
    [Fact]
    public void Tensor_count_at_cap() =>
        Assert.Equal(4_096, Read(new GgufBuilder { TensorCount = 4_096 }.Build()).TensorCount);

    [Fact]
    public void Metadata_count_at_cap()
    {
        var builder = new GgufBuilder();
        for (int i = 0; i < 1_024; i++)
        {
            builder.AddUInt32($"a.k{i}", (uint)i);
        }

        Assert.Equal(1_024, Read(builder.Build()).Metadata.Values.Count);
    }

    [Fact]
    public void Key_at_cap() =>
        Assert.True(Read(new GgufBuilder().AddUInt32(new string('a', 256), 1).Build()).Metadata.Contains(new string('a', 256)));

    [Fact]
    public void String_at_cap() =>
        Assert.Equal(1 << 20, Read(new GgufBuilder().AddString("a.b", new string('x', 1 << 20)).Build()).Metadata.GetString("a.b").Length);

    [Fact]
    public void Array_at_cap() =>
        Assert.True(Read(new GgufBuilder().Add("a.b", GgufBuilder.TypeArray, w => { w.Write(GgufBuilder.TypeUInt8); w.Write(1UL << 20); w.Write(new byte[1 << 20]); }).Build()).Metadata.Values["a.b"].Value is byte[] { Length: 1 << 20 });

    // Security review L1: the header and metadata have a total size budget, as parsed metadata takes about 11 times
    // its file size in memory.
    [Fact]
    public void Metadata_beyond_the_size_budget()
    {
        string oneMiB = new('x', 1 << 20);
        GgufBuilder builder = new GgufBuilder().AddStringArray("a.b", [.. Enumerable.Repeat(oneMiB, 64)]);
        ModelFileException ex = Rejects(builder, ModelFileErrorCodes.LimitExceeded);
        Assert.Contains("section's limit", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Metadata_count_beyond_end_of_file() =>
        Rejects(new GgufBuilder { MetadataCountOverride = 2 }.AddUInt32("a.b", 1), ModelFileErrorCodes.LimitExceeded);

    // V5, V7: lengths are checked before anything is allocated.
    [Fact]
    public void String_longer_than_cap_is_rejected_before_allocation() =>
        Rejects(new GgufBuilder().Add("a.b", GgufBuilder.TypeString, w => w.Write(1UL << 40)), ModelFileErrorCodes.LimitExceeded);

    [Fact]
    public void String_longer_than_the_file() =>
        Rejects(new GgufBuilder().Add("a.b", GgufBuilder.TypeString, w => w.Write(1_000UL)), ModelFileErrorCodes.LimitExceeded);

    [Fact]
    public void String_that_is_not_utf8() =>
        Rejects(new GgufBuilder().Add("a.b", GgufBuilder.TypeString, w => { w.Write(2UL); w.Write(new byte[] { 0xC3, 0x28 }); }), ModelFileErrorCodes.Metadata);

    // V6
    [Fact]
    public void Key_longer_than_cap() =>
        Rejects(new GgufBuilder().AddUInt32(new string('a', 257), 1), ModelFileErrorCodes.LimitExceeded);

    [Theory]
    [InlineData("")]
    [InlineData("General.name")]
    [InlineData("a..b")]
    [InlineData(".a")]
    [InlineData("a.")]
    [InlineData("a b")]
    [InlineData("aé")]
    public void Malformed_key(string key) =>
        Rejects(new GgufBuilder().AddUInt32(key, 1), ModelFileErrorCodes.Metadata);

    [Fact]
    public void Architecture_keys_with_hyphens_and_digits_are_valid() =>
        Assert.True(Read(new GgufBuilder().AddUInt32("bitnet-b1.58.block_count", 30).Build()).Metadata.Contains("bitnet-b1.58.block_count"));

    // V8
    [Fact]
    public void Array_longer_than_cap() =>
        Rejects(new GgufBuilder().Add("a.b", GgufBuilder.TypeArray, w => { w.Write(GgufBuilder.TypeUInt8); w.Write((1UL << 20) + 1); }), ModelFileErrorCodes.LimitExceeded);

    [Fact]
    public void Array_longer_than_the_file_is_rejected_before_allocation() =>
        Rejects(new GgufBuilder().Add("a.b", GgufBuilder.TypeArray, w => { w.Write(GgufBuilder.TypeString); w.Write(1UL << 20); }), ModelFileErrorCodes.LimitExceeded);

    [Fact]
    public void Nested_arrays() =>
        Rejects(new GgufBuilder().Add("a.b", GgufBuilder.TypeArray, w => { w.Write(GgufBuilder.TypeArray); w.Write(0UL); }), ModelFileErrorCodes.Metadata);

    // V9
    [Fact]
    public void Unknown_value_type() =>
        Rejects(new GgufBuilder().Add("a.b", 13, w => w.Write(0u)), ModelFileErrorCodes.Metadata);

    [Fact]
    public void Unknown_array_element_type() =>
        Rejects(new GgufBuilder().Add("a.b", GgufBuilder.TypeArray, w => { w.Write(13u); w.Write(0UL); }), ModelFileErrorCodes.Metadata);

    [Fact]
    public void Bool_other_than_0_or_1() =>
        Rejects(new GgufBuilder().AddBoolByte("a.b", 2), ModelFileErrorCodes.Metadata);

    // V10
    [Fact]
    public void Duplicate_key() =>
        Rejects(new GgufBuilder().AddUInt32("a.b", 1).AddUInt32("a.b", 2), ModelFileErrorCodes.Metadata);

    [Fact]
    public void Every_truncation_of_a_valid_header_is_rejected_with_a_code()
    {
        byte[] bytes = GgufBuilder.BitNet().AddStringArray("tokenizer.ggml.tokens", "a", "b").Build();
        for (int length = 0; length < bytes.Length; length++)
        {
            ModelFileException ex = Assert.Throws<ModelFileException>(() => Read(bytes[..length]));
            Assert.StartsWith("MN100", ex.Code, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void Corrupt_bytes_never_escape_as_another_exception()
    {
        byte[] valid = GgufBuilder.BitNet().AddStringArray("tokenizer.ggml.tokens", "a", "b").Build();
        var random = new Random(20261118);
        for (int run = 0; run < 2_000; run++)
        {
            byte[] bytes = (byte[])valid.Clone();
            for (int flips = random.Next(1, 4); flips > 0; flips--)
            {
                bytes[random.Next(bytes.Length)] = (byte)random.Next(256);
            }

            try
            {
                Read(bytes);
            }
            catch (ModelFileException)
            {
                // Rejected with a code: the expected outcome for most corruptions.
            }
        }
    }

    [Fact]
    public void Missing_file_is_an_io_error()
    {
        string path = Path.Combine(Path.GetTempPath(), $"minmini-missing-{Guid.NewGuid():N}.gguf");
        Assert.Equal(ModelFileErrorCodes.Io, Assert.Throws<ModelFileException>(() => GgufHeaderReader.ReadFile(path)).Code);
    }

    [Fact]
    public void Reads_from_a_file()
    {
        string path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, GgufBuilder.BitNet().Build());
        try
        {
            Assert.Equal("bitnet-b1.58", GgufHeaderReader.ReadFile(path).Metadata.GetString("general.architecture"));
        }
        finally
        {
            File.Delete(path);
        }
    }
}

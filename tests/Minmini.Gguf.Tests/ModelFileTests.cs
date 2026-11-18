using Minmini.Testing;
using Xunit;

namespace Minmini.Gguf.Tests;

public sealed class ModelFileTests
{
    private static ModelFileException Rejects(GgufBuilder builder, string code)
    {
        ModelFileException ex = Assert.Throws<ModelFileException>(() => ModelFile.Validate(new MemoryStream(builder.Build())));
        Assert.Equal(code, ex.Code);
        return ex;
    }

    private static string TempPath() => Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");

    [Fact]
    public void Opens_a_valid_model_and_reads_tensor_bytes()
    {
        byte[] bytes = GgufBuilder.TinyBitNet(blocks: 2).Build();
        string path = TempPath();
        File.WriteAllBytes(path, bytes);
        try
        {
            using IModelFile model = ModelFile.Open(path);

            Assert.Equal(2 + (11 * 2), model.Tensors.Count);
            Assert.Equal(128, model.Hyperparameters.EmbeddingLength);
            foreach (TensorInfo tensor in model.Tensors)
            {
                byte[] copy = new byte[tensor.ByteLength];
                model.CopyTensor(tensor, copy);
                Assert.Equal(bytes.AsSpan((int)tensor.FileOffset, (int)tensor.ByteLength).ToArray(), copy);
            }

            TensorInfo q = model.GetTensor("blk.1.attn_q.weight");
            Assert.Equal(TensorType.I2S, q.Type);
            Assert.Equal([128L, 128L], q.Shape);
            Assert.Equal((128 * 128 / 4) + 32, q.ByteLength);
            Assert.Equal(ModelFileErrorCodes.TensorShape, Assert.Throws<ModelFileException>(() => model.GetTensor("output.weight")).Code);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void A_rejected_file_is_left_closed()
    {
        string path = TempPath();
        File.WriteAllBytes(path, GgufBuilder.TinyBitNet().WithoutTensor("output_norm.weight").Build());
        Assert.Throws<ModelFileException>(() => ModelFile.Open(path));
        File.Delete(path);
        Assert.False(File.Exists(path));
    }

    [Fact]
    public void Missing_file_is_an_io_error() =>
        Assert.Equal(ModelFileErrorCodes.Io, Assert.Throws<ModelFileException>(() => ModelFile.Open(TempPath())).Code);

    // V11
    [Fact]
    public void Duplicate_tensor_name() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("blk.0.attn_norm.weight", t => t with { Name = "blk.0.ffn_norm.weight" }), ModelFileErrorCodes.TensorShape);

    [Fact]
    public void Tensor_name_longer_than_64_bytes() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Name = new string('x', 65) }), ModelFileErrorCodes.LimitExceeded);

    [Fact]
    public void Tensor_name_with_a_control_character() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Name = "output\nnorm" }), ModelFileErrorCodes.TensorShape);

    // V12
    [Fact]
    public void No_dimensions() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Shape = [] }), ModelFileErrorCodes.TensorShape);

    [Fact]
    public void Five_dimensions() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Shape = [128, 1, 1, 1, 1] }), ModelFileErrorCodes.TensorShape);

    [Fact]
    public void Zero_dimension() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Shape = [0] }), ModelFileErrorCodes.TensorShape);

    [Fact]
    public void Element_count_overflows() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Shape = [1UL << 40, 1UL << 40] }), ModelFileErrorCodes.TensorShape);

    [Fact]
    public void Unknown_tensor_type() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Type = 2 }), ModelFileErrorCodes.UnexpectedTensorType);

    [Fact]
    public void I2S_row_not_whole_blocks() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("blk.0.attn_q.weight", t => t with { Shape = [64, 256] }), ModelFileErrorCodes.TensorShape);

    // V13
    [Fact]
    public void Misaligned_offset() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("token_embd.weight", t => t with { OffsetOverride = 4 }), ModelFileErrorCodes.TensorLayout);

    [Theory]
    [InlineData("output\u202Enorm")]
    [InlineData("output\u200Bnorm")]
    [InlineData("output norm")]
    [InlineData("outputé")]
    public void Tensor_name_outside_printable_ascii(string name) =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Name = name }), ModelFileErrorCodes.TensorShape);

    [Fact]
    public void Tensor_larger_than_an_array_is_a_limit_error() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { Shape = [1UL << 30] }), ModelFileErrorCodes.LimitExceeded);

    [Fact]
    public void Shape_cannot_be_changed_through_a_cast()
    {
        (_, _, IReadOnlyList<TensorInfo> tensors) = ModelFile.Validate(new MemoryStream(GgufBuilder.TinyBitNet().Build()));
        Assert.False(tensors[0].Shape is long[]);
    }

    // Code review m1: the data section starting past the end of the file used to wrap the bounds check.
    [Fact]
    public void Data_section_starting_past_the_end_of_the_file()
    {
        GgufBuilder builder = GgufBuilder.TinyBitNet().Add("general.alignment", GgufBuilder.TypeUInt32, w => w.Write(65_536u));
        builder.Alignment = 65_536;
        byte[] bytes = builder.Build()[..10_000];
        ModelFileException ex = Assert.Throws<ModelFileException>(() => ModelFile.Validate(new MemoryStream(bytes)));
        Assert.Equal(ModelFileErrorCodes.TensorLayout, ex.Code);
        Assert.Contains("tensor data would start at byte 65536", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Tensor_past_end_of_file() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { OffsetOverride = 1UL << 40 }), ModelFileErrorCodes.TensorLayout);

    [Fact]
    public void Offset_near_ulong_max_does_not_wrap() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { OffsetOverride = ulong.MaxValue - 31 }), ModelFileErrorCodes.TensorLayout);

    // V14
    [Fact]
    public void Overlapping_tensors() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { OffsetOverride = 0 }), ModelFileErrorCodes.TensorLayout);

    [Fact]
    public void Gap_between_tensors()
    {
        // Move the last tensor 64 bytes further than its natural offset.
        IReadOnlyList<TensorInfo> natural = ModelFile.Validate(new MemoryStream(GgufBuilder.TinyBitNet().Build())).Tensors;
        long dataStart = natural.Min(t => t.FileOffset);
        ulong last = (ulong)(natural.Single(t => t.Name == "output_norm.weight").FileOffset - dataStart);
        Assert.Contains("unused bytes", Rejects(GgufBuilder.TinyBitNet().WithTensor("output_norm.weight", t => t with { OffsetOverride = last + 64 }), ModelFileErrorCodes.TensorLayout).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Bytes_after_the_last_tensor() =>
        Rejects(new GgufBuilderWithTrailing(64).Builder, ModelFileErrorCodes.TensorLayout);

    // V16
    [Fact]
    public void Missing_tensor() =>
        Assert.Contains("output_norm.weight", Rejects(GgufBuilder.TinyBitNet().WithoutTensor("output_norm.weight"), ModelFileErrorCodes.TensorShape).Message, StringComparison.Ordinal);

    [Fact]
    public void Unexpected_tensor() =>
        Rejects(GgufBuilder.TinyBitNet().AddTensor("output.weight", GgufBuilder.TensorF32, [128], new byte[512]), ModelFileErrorCodes.TensorShape);

    [Fact]
    public void Wrong_shape() =>
        Rejects(GgufBuilder.TinyBitNet().WithTensor("blk.1.ffn_down.weight", t => t with { Shape = [128, 128], Data = new byte[(128 * 128 / 4) + 32] }), ModelFileErrorCodes.TensorShape);

    [Fact]
    public void Wrong_type_is_reported_as_in_the_developer_experience_example()
    {
        ModelFileException ex = Rejects(
            GgufBuilder.TinyBitNet().WithTensor("blk.1.attn_q.weight", t => t with { Type = GgufBuilder.TensorF16, Data = new byte[128 * 128 * 2] }),
            ModelFileErrorCodes.UnexpectedTensorType);
        Assert.Equal("tensor 'blk.1.attn_q.weight' declares type F16, expected I2_S.", ex.Message);
    }

    [Fact]
    public void Every_truncation_of_a_valid_file_is_rejected_with_a_code()
    {
        // Every length through the directory, then a sample across the tensor data.
        byte[] bytes = GgufBuilder.TinyBitNet(blocks: 1).Build();
        int dataStart = (int)ModelFile.Validate(new MemoryStream(bytes)).Tensors.Min(t => t.FileOffset);
        for (int length = 0; length < bytes.Length; length += length < dataStart + 64 ? 1 : 61)
        {
            ModelFileException ex = Assert.Throws<ModelFileException>(() => ModelFile.Validate(new MemoryStream(bytes[..length])));
            Assert.StartsWith("MN100", ex.Code, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void Corrupt_bytes_never_escape_as_another_exception()
    {
        byte[] valid = GgufBuilder.TinyBitNet(blocks: 1).Build();
        var random = new Random(20261118);
        for (int run = 0; run < 2_000; run++)
        {
            byte[] bytes = (byte[])valid.Clone();
            for (int flips = random.Next(1, 4); flips > 0; flips--)
            {
                // Corrupt the header and directory, where the checks are; tensor data is opaque here.
                bytes[random.Next(Math.Min(bytes.Length, 2_048))] = (byte)random.Next(256);
            }

            try
            {
                ModelFile.Validate(new MemoryStream(bytes));
            }
            catch (ModelFileException)
            {
                // Rejected with a code.
            }
        }
    }

    // A valid tiny model with bytes appended after the last tensor.
    private sealed class GgufBuilderWithTrailing(int trailing)
    {
        public GgufBuilder Builder { get; } = Make(trailing);

        private static GgufBuilder Make(int trailing)
        {
            GgufBuilder builder = GgufBuilder.TinyBitNet();
            builder.TrailingBytes = trailing;
            return builder;
        }
    }
}

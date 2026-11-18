using Minmini.Testing;
using Xunit;

namespace Minmini.Gguf.Tests;

/// <summary>
/// P1-T06: malformed files through the public entry point, from disk. Each rule also has a focused test next to
/// its reader; these confirm that what a caller sees is a coded ModelFileException, the file is not left open,
/// and nothing else escapes.
/// </summary>
public sealed class MalformedFileTests
{
    private static string Open(byte[] bytes)
    {
        string path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, bytes);
        try
        {
            ModelFileException ex = Assert.Throws<ModelFileException>(() => ModelFile.Open(path).Dispose());
            return ex.Code;
        }
        finally
        {
            // Fails on Windows if a rejected file were left open.
            File.Delete(path);
        }
    }

    private static readonly byte[] s_valid = GgufBuilder.TinyBitNet(blocks: 1).Build();

    public static TheoryData<int> TruncationPoints() =>
        [0, 3, 23, 24, 100, 700, 1_500, s_valid.Length / 2, s_valid.Length - 1];

    [Theory]
    [MemberData(nameof(TruncationPoints))]
    public void Truncated_file(int length) =>
        Assert.StartsWith("MN100", Open(s_valid[..length]), StringComparison.Ordinal);

    [Fact]
    public void Empty_file() => Assert.Equal(ModelFileErrorCodes.NotGguf, Open([]));

    [Fact]
    public void Bad_tensor_offset() =>
        Assert.Equal(ModelFileErrorCodes.TensorLayout, Open(GgufBuilder.TinyBitNet(blocks: 1).WithTensor("output_norm.weight", t => t with { OffsetOverride = 1UL << 40 }).Build()));

    [Fact]
    public void Misaligned_tensor_offset() =>
        Assert.Equal(ModelFileErrorCodes.TensorLayout, Open(GgufBuilder.TinyBitNet(blocks: 1).WithTensor("token_embd.weight", t => t with { OffsetOverride = 8 }).Build()));

    [Fact]
    public void Oversized_tensor_count() =>
        Assert.Equal(ModelFileErrorCodes.LimitExceeded, Open(new GgufBuilder { TensorCountOverride = ulong.MaxValue }.Build()));

    [Fact]
    public void Oversized_metadata_count() =>
        Assert.Equal(ModelFileErrorCodes.LimitExceeded, Open(new GgufBuilder { MetadataCountOverride = ulong.MaxValue }.Build()));

    [Fact]
    public void Oversized_array() =>
        Assert.Equal(ModelFileErrorCodes.LimitExceeded, Open(GgufBuilder.TinyBitNet(blocks: 1).Add("tokenizer.ggml.tokens", GgufBuilder.TypeArray, w => { w.Write(GgufBuilder.TypeString); w.Write(ulong.MaxValue); }).Build()));

    [Fact]
    public void Oversized_dimensions() =>
        Assert.Equal(ModelFileErrorCodes.TensorShape, Open(GgufBuilder.TinyBitNet(blocks: 1).WithTensor("output_norm.weight", t => t with { Shape = [ulong.MaxValue] }).Build()));

    [Fact]
    public void Unknown_tensor_type() =>
        Assert.Equal(ModelFileErrorCodes.UnexpectedTensorType, Open(GgufBuilder.TinyBitNet(blocks: 1).WithTensor("output_norm.weight", t => t with { Type = 42 }).Build()));

    [Fact]
    public void Wrong_tensor_type_for_its_role() =>
        Assert.Equal(ModelFileErrorCodes.UnexpectedTensorType, Open(GgufBuilder.TinyBitNet(blocks: 1).WithTensor("blk.0.ffn_norm.weight", t => t with { Type = GgufBuilder.TensorF16, Data = new byte[128 * 2] }).Build()));

    [Fact]
    public void Ternary_weights_stored_as_float() =>
        Assert.Equal(ModelFileErrorCodes.UnexpectedTensorType, Open(GgufBuilder.TinyBitNet(blocks: 1).WithTensor("blk.0.attn_q.weight", t => t with { Type = GgufBuilder.TensorF32, Data = new byte[128 * 128 * 4] }).Build()));

    [Fact]
    public void Random_corruption_never_escapes_as_another_exception()
    {
        var random = new Random(6);
        for (int run = 0; run < 200; run++)
        {
            byte[] bytes = (byte[])s_valid.Clone();
            bytes[random.Next(Math.Min(bytes.Length, 2_048))] = (byte)random.Next(256);
            string path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
            File.WriteAllBytes(path, bytes);
            try
            {
                ModelFile.Open(path).Dispose();
            }
            catch (ModelFileException)
            {
                // Rejected with a code.
            }
            finally
            {
                File.Delete(path);
            }
        }
    }
}

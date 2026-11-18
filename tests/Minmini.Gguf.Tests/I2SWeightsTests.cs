using System.Buffers.Binary;
using Minmini.Testing;
using Xunit;

namespace Minmini.Gguf.Tests;

public sealed class I2SWeightsTests
{
    [Fact]
    public void Byte_k_of_a_block_holds_weights_k_k32_k64_k96_high_bits_first()
    {
        // Codes 0, 1, 2 in bits 7-6, 5-4, 3-2 of byte 0; bits 1-0 hold code 1 (zero).
        byte[] packed = new byte[32];
        Array.Fill(packed, (byte)0b01_01_01_01);
        packed[0] = 0b00_01_10_01;
        sbyte[] row = new sbyte[128];

        I2SWeights.UnpackRow(packed, row, "t");

        Assert.Equal(-1, row[0]);
        Assert.Equal(0, row[32]);
        Assert.Equal(1, row[64]);
        Assert.Equal(0, row[96]);
        Assert.All(row.Where((_, i) => i is not (0 or 32 or 64 or 96)), d => Assert.Equal(0, d));
    }

    [Theory]
    [InlineData(128, 1)]
    [InlineData(256, 3)]
    [InlineData(2560, 2)]
    public void Unpacks_what_the_independent_packer_wrote(int rowLength, int rows)
    {
        var random = new Random(rowLength + rows);
        sbyte[] digits = new sbyte[rowLength * rows];
        for (int i = 0; i < digits.Length; i++)
        {
            digits[i] = (sbyte)(random.Next(3) - 1);
        }

        byte[] tensor = GgufBuilder.PackI2S(digits, rowLength, 1.25f);
        Assert.Equal(1.25f, I2SWeights.ReadScale(tensor, "t"));
        for (int r = 0; r < rows; r++)
        {
            sbyte[] row = new sbyte[rowLength];
            I2SWeights.UnpackRow(tensor.AsSpan(r * rowLength / 4, rowLength / 4), row, "t");
            Assert.Equal(digits.AsSpan(r * rowLength, rowLength).ToArray(), row);
        }
    }

    [Fact]
    public void Code_3_is_corrupt_data()
    {
        byte[] packed = new byte[32];
        Array.Fill(packed, (byte)0b01_01_01_01);
        packed[31] = 0b01_01_01_11;
        Assert.Equal(ModelFileErrorCodes.TensorData, Assert.Throws<ModelFileException>(() => I2SWeights.UnpackRow(packed, new sbyte[128], "t")).Code);
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(-1f)]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(65_505f)]
    [InlineData(float.MaxValue)]
    public void Scale_must_be_finite_positive_and_at_most_the_cap(float scale)
    {
        byte[] tensor = new byte[32 + 32];
        BinaryPrimitives.WriteSingleLittleEndian(tensor.AsSpan(32), scale);
        Assert.Equal(ModelFileErrorCodes.TensorData, Assert.Throws<ModelFileException>(() => I2SWeights.ReadScale(tensor, "t")).Code);
    }

    [Fact]
    public void Scale_at_the_cap_is_accepted()
    {
        byte[] tensor = new byte[32 + 32];
        BinaryPrimitives.WriteSingleLittleEndian(tensor.AsSpan(32), I2SWeights.MaxScale);
        Assert.Equal(I2SWeights.MaxScale, I2SWeights.ReadScale(tensor, "t"));
    }

    [Fact]
    public void The_28_bytes_after_the_scale_are_ignored()
    {
        byte[] tensor = new byte[32 + 32];
        BinaryPrimitives.WriteSingleLittleEndian(tensor.AsSpan(32), 2f);
        tensor.AsSpan(36).Fill(0xFF);
        Assert.Equal(2f, I2SWeights.ReadScale(tensor, "t"));
    }

    [Fact]
    public void Row_length_must_be_whole_blocks() =>
        Assert.Throws<ArgumentException>(() => I2SWeights.UnpackRow(new byte[16], new sbyte[64], "t"));

    [Fact]
    public void Packed_length_must_match_the_row() =>
        Assert.Throws<ArgumentException>(() => I2SWeights.UnpackRow(new byte[31], new sbyte[128], "t"));

    [Theory]
    [InlineData(0b11_00_00_00)]
    [InlineData(0b00_11_00_00)]
    [InlineData(0b00_00_11_00)]
    [InlineData(0b00_00_00_11)]
    public void ValidateCodes_finds_code_3_in_any_position(int b)
    {
        byte[] packed = new byte[64];
        Array.Fill(packed, (byte)0b10_01_00_10);
        I2SWeights.ValidateCodes(packed, "t");
        packed[40] = (byte)b;
        Assert.Equal(ModelFileErrorCodes.TensorData, Assert.Throws<ModelFileException>(() => I2SWeights.ValidateCodes(packed, "t")).Code);
    }
}

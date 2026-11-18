using Minmini.Testing;
using Xunit;

namespace Minmini.Kernels.Tests;

public sealed class ScalarTernaryKernelTests
{
    private static readonly ScalarTernaryKernel s_kernel = new();

    private static (sbyte[] Digits, byte[] Packed) RandomWeights(Random random, int rowLength, int rows)
    {
        sbyte[] digits = new sbyte[rowLength * rows];
        for (int i = 0; i < digits.Length; i++)
        {
            digits[i] = (sbyte)(random.Next(3) - 1);
        }

        byte[] tensor = GgufBuilder.PackI2S(digits, rowLength, 1f);
        return (digits, tensor[..^32]);
    }

    [Theory]
    [InlineData(128, 1)]
    [InlineData(256, 5)]
    [InlineData(2560, 3)]
    [InlineData(6912, 2)]
    public void Equals_the_naive_sum_over_unpacked_digits(int rowLength, int rows)
    {
        var random = new Random(rowLength * 31 + rows);
        (sbyte[] digits, byte[] packed) = RandomWeights(random, rowLength, rows);
        sbyte[] x = new sbyte[rowLength];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (sbyte)random.Next(-128, 128);
        }

        int[] output = new int[rows];
        s_kernel.MultiplyRows(packed, x, output);

        for (int r = 0; r < rows; r++)
        {
            long expected = 0;
            for (int c = 0; c < rowLength; c++)
            {
                expected += digits[(r * rowLength) + c] * x[c];
            }

            Assert.Equal(expected, output[r]);
        }
    }

    // The bound in ScalarTernaryKernel's remarks, tested at the longest row the kernel accepts.
    [Theory]
    [InlineData(0xAA, (sbyte)-128, -128L)]
    [InlineData(0x00, (sbyte)-128, 128L)]
    [InlineData(0xAA, (sbyte)127, 127L)]
    public void Sums_exactly_at_the_overflow_bound(byte allCodes, sbyte activation, long perWeight)
    {
        int rowLength = ScalarTernaryKernel.MaxRowLength / 128 * 128;
        byte[] packed = new byte[rowLength / 4];
        Array.Fill(packed, allCodes);
        sbyte[] x = new sbyte[rowLength];
        Array.Fill(x, activation);
        int[] output = new int[1];

        s_kernel.MultiplyRows(packed, x, output);

        Assert.Equal(perWeight * rowLength, output[0]);
    }

    [Fact]
    public void Rejects_a_row_longer_than_the_bound() =>
        Assert.Throws<ArgumentException>(() => s_kernel.MultiplyRows(new byte[(ScalarTernaryKernel.MaxRowLength / 128 * 128 + 128) / 4], new sbyte[(ScalarTernaryKernel.MaxRowLength / 128 * 128) + 128], new int[1]));

    [Theory]
    [InlineData(0)]
    [InlineData(64)]
    [InlineData(200)]
    public void Rejects_rows_that_are_not_whole_blocks(int rowLength) =>
        Assert.Throws<ArgumentException>(() => s_kernel.MultiplyRows(new byte[rowLength / 4], new sbyte[rowLength], new int[1]));

    [Fact]
    public void Rejects_packed_bytes_that_do_not_match_the_rows() =>
        Assert.Throws<ArgumentException>(() => s_kernel.MultiplyRows(new byte[32 * 3], new sbyte[128], new int[2]));
}

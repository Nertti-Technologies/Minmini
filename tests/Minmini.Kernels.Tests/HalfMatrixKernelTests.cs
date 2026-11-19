using System.Runtime.Intrinsics;
using Xunit;

namespace Minmini.Kernels.Tests;

/// <summary>
/// Decision 51: the output-head kernels follow one summation order, so every kernel gives the same bits. The order is
/// written out again here, independently, and the scalar kernel is checked against it; the vector kernel is checked
/// against scalar on every CPU that accelerates 128-bit vectors.
/// </summary>
public sealed class HalfMatrixKernelTests
{
    private static readonly ScalarHalfMatrixKernel s_scalar = new();

    // The contract: lane i % 32, products and sums rounded separately, then halves folded 16, 8, 4, then (0+2)+(1+3).
    private static float Ordered(ReadOnlySpan<Half> row, ReadOnlySpan<float> x)
    {
        float[] lanes = new float[32];
        for (int i = 0; i < x.Length; i++)
        {
            float product = (float)row[i] * x[i];
            lanes[i % 32] = lanes[i % 32] + product;
        }

        foreach (int width in new[] { 16, 8, 4 })
        {
            for (int l = 0; l < width; l++)
            {
                lanes[l] = lanes[l] + lanes[l + width];
            }
        }

        return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    }

    private static VectorHalfMatrixKernel Vector()
    {
        if (!Vector128.IsHardwareAccelerated)
        {
            string[] required = (Environment.GetEnvironmentVariable("MINMINI_REQUIRED_KERNELS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            Assert.False(required.Length > 0, "Every CI runner accelerates 128-bit vectors; this one does not.");
            Assert.Skip("This runtime does not accelerate 128-bit vectors.");
        }

        return new VectorHalfMatrixKernel();
    }

    // Every finite half bit pattern class: zeros of both signs, subnormals, normals up to the largest, both signs.
    private static (Half[] Rows, float[] X) Random(int seed, int rows, int length)
    {
        var random = new Random(seed);
        Half[] weights = new Half[rows * length];
        for (int i = 0; i < weights.Length; i++)
        {
            ushort bits;
            do
            {
                bits = (ushort)random.Next(0x10000);
            }
            while ((bits & 0x7C00) == 0x7C00);
            weights[i] = BitConverter.UInt16BitsToHalf(bits);
        }

        float[] x = new float[length];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)((random.NextDouble() * 2) - 1) * MathF.Pow(2, random.Next(-20, 8));
        }

        return (weights, x);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(7, 3)]
    [InlineData(31, 2)]
    [InlineData(32, 5)]
    [InlineData(33, 2)]
    [InlineData(100, 3)]
    [InlineData(2560, 4)]
    [InlineData(2561, 2)]
    public void Scalar_follows_the_written_order(int length, int rows)
    {
        (Half[] weights, float[] x) = Random(length + rows, rows, length);
        float[] output = new float[rows];
        s_scalar.MultiplyRows(weights, x, output);
        for (int r = 0; r < rows; r++)
        {
            Assert.Equal(BitConverter.SingleToInt32Bits(Ordered(weights.AsSpan(r * length, length), x)), BitConverter.SingleToInt32Bits(output[r]));
        }
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(7, 3)]
    [InlineData(31, 2)]
    [InlineData(32, 5)]
    [InlineData(33, 2)]
    [InlineData(100, 3)]
    [InlineData(2560, 9)]
    [InlineData(2561, 2)]
    [InlineData(6912, 2)]
    public void Vector_equals_scalar_bit_for_bit(int length, int rows)
    {
        VectorHalfMatrixKernel vector = Vector();
        (Half[] weights, float[] x) = Random((length * 7) + rows, rows, length);
        float[] expected = new float[rows], actual = new float[rows];
        s_scalar.MultiplyRows(weights, x, expected);
        vector.MultiplyRows(weights, x, actual);
        Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), actual.Select(BitConverter.SingleToInt32Bits));
    }

    // Each half converts exactly: every one of the 63,488 finite patterns, and both infinities, times 1 in lane 0.
    [Fact]
    public void Vector_converts_every_half_exactly()
    {
        VectorHalfMatrixKernel vector = Vector();
        Half[] all = [.. Enumerable.Range(0, 0x10000).Select(b => BitConverter.UInt16BitsToHalf((ushort)b)).Where(h => !Half.IsNaN(h))];
        float[] x = new float[32];
        x[0] = 1f;
        Half[] rows = new Half[all.Length * 32];
        for (int i = 0; i < all.Length; i++)
        {
            rows[i * 32] = all[i];
        }

        float[] output = new float[all.Length];
        vector.MultiplyRows(rows, x, output);
        for (int i = 0; i < all.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits((float)all[i] + 0f) == BitConverter.SingleToInt32Bits(output[i]), $"half 0x{BitConverter.HalfToUInt16Bits(all[i]):X4}");
        }
    }

    [Fact]
    public void Both_reject_the_same_arguments()
    {
        foreach (IHalfMatrixKernel kernel in new IHalfMatrixKernel[] { s_scalar, new VectorHalfMatrixKernel() })
        {
            Assert.Throws<ArgumentException>(() => kernel.MultiplyRows(new Half[4], Array.Empty<float>(), new float[1]));
            Assert.Throws<ArgumentException>(() => kernel.MultiplyRows(new Half[5], new float[4], new float[1]));
        }
    }
}

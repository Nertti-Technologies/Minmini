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
            Assert.Throws<ArgumentException>(() => kernel.MultiplyRows(new Half[4], 4, Array.Empty<float>(), new float[1]));
            Assert.Throws<ArgumentOutOfRangeException>(() => kernel.MultiplyRows(new Half[8], 3, new float[4], new float[2]));
            Assert.Throws<ArgumentException>(() => kernel.MultiplyRows(new Half[13], 10, new float[4], new float[2]));
            Assert.Throws<ArgumentException>(() => kernel.AccumulateScaled(new Half[4], 1f, new float[5]));
        }
    }

    // Decision 62: one key/value head's keys, one cache width apart. Rows laid out `stride` apart in a buffer whose gaps
    // hold other values, so a kernel that reads a gap gives different bits.
    private static (Half[] Rows, float[] X) Strided(int seed, int rows, int length, int stride)
    {
        (Half[] dense, float[] x) = Random(seed, rows, length);
        (Half[] gaps, _) = Random(seed + 1, rows, stride);
        Half[] buffer = gaps[..((rows - 1) * stride + length)];
        for (int r = 0; r < rows; r++)
        {
            dense.AsSpan(r * length, length).CopyTo(buffer.AsSpan(r * stride));
        }

        return (buffer, x);
    }

    [Theory]
    [InlineData(1, 3, 1)]
    [InlineData(7, 4, 9)]
    [InlineData(33, 3, 64)]
    [InlineData(128, 5, 640)]
    [InlineData(128, 466, 640)]
    [InlineData(100, 2, 500)]
    public void Strided_scalar_follows_the_written_order(int length, int rows, int stride)
    {
        (Half[] buffer, float[] x) = Strided(length + rows + stride, rows, length, stride);
        float[] output = new float[rows];
        s_scalar.MultiplyRows(buffer, stride, x, output);
        for (int r = 0; r < rows; r++)
        {
            Assert.Equal(BitConverter.SingleToInt32Bits(Ordered(buffer.AsSpan(r * stride, length), x)), BitConverter.SingleToInt32Bits(output[r]));
        }
    }

    [Theory]
    [InlineData(1, 3, 1)]
    [InlineData(7, 4, 9)]
    [InlineData(31, 2, 31)]
    [InlineData(33, 3, 64)]
    [InlineData(100, 2, 500)]
    [InlineData(128, 5, 128)]
    [InlineData(128, 5, 640)]
    [InlineData(128, 466, 640)]
    [InlineData(129, 3, 645)]
    public void Strided_vector_equals_scalar_bit_for_bit(int length, int rows, int stride)
    {
        VectorHalfMatrixKernel vector = Vector();
        (Half[] buffer, float[] x) = Strided((length * 7) + rows + stride, rows, length, stride);
        float[] expected = new float[rows], actual = new float[rows];
        s_scalar.MultiplyRows(buffer, stride, x, expected);
        vector.MultiplyRows(buffer, stride, x, actual);
        Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), actual.Select(BitConverter.SingleToInt32Bits));
    }

    // The contiguous form is the strided form with stride = length, on both kernels.
    [Fact]
    public void Contiguous_rows_are_strided_rows_one_length_apart()
    {
        (Half[] weights, float[] x) = Random(11, 6, 130);
        foreach (IHalfMatrixKernel kernel in new IHalfMatrixKernel[] { s_scalar, Vector() })
        {
            float[] contiguous = new float[6], strided = new float[6];
            kernel.MultiplyRows(weights, x, contiguous);
            kernel.MultiplyRows(weights, 130, x, strided);
            Assert.Equal(contiguous.Select(BitConverter.SingleToInt32Bits), strided.Select(BitConverter.SingleToInt32Bits));
        }
    }

    // The largest finite halves times large activations: sums that overflow to infinity, and products near the float
    // range, give the same bits on both kernels.
    [Theory]
    [InlineData(1e30f)]
    [InlineData(1e34f)]
    [InlineData(-3e38f)]
    public void Strided_extremes_match(float activation)
    {
        VectorHalfMatrixKernel vector = Vector();
        const int length = 128, stride = 640, rows = 4;
        Half[] buffer = new Half[((rows - 1) * stride) + length];
        float[] x = new float[length];
        for (int i = 0; i < buffer.Length; i++)
        {
            buffer[i] = BitConverter.UInt16BitsToHalf((ushort)(i % 3 == 0 ? 0xFBFF : 0x7BFF));
        }

        for (int i = 0; i < length; i++)
        {
            x[i] = i % 5 == 0 ? -activation : activation;
        }

        float[] expected = new float[rows], actual = new float[rows];
        s_scalar.MultiplyRows(buffer, stride, x, expected);
        vector.MultiplyRows(buffer, stride, x, actual);
        Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), actual.Select(BitConverter.SingleToInt32Bits));
    }

    // Decision 62: the value sum. Each element is output + scale * value, product and sum rounded separately, on both
    // kernels; written out again here as the expression the forward pass used before (PB-T04a).
    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(9)]
    [InlineData(128)]
    [InlineData(131)]
    public void Accumulate_scaled_is_the_written_expression_on_both_kernels(int length)
    {
        (Half[] values, float[] start) = Random(length, 20, length);
        var random = new Random(length + 1);
        float[] scales = [.. Enumerable.Range(0, 20).Select(_ => (float)(Half)(float)random.NextDouble())];
        float[] expected = [.. start];
        for (int j = 0; j < 20; j++)
        {
            for (int d = 0; d < length; d++)
            {
                float product = scales[j] * (float)values[(j * length) + d];
                expected[d] = expected[d] + product;
            }
        }

        foreach (IHalfMatrixKernel kernel in new IHalfMatrixKernel[] { s_scalar, Vector() })
        {
            float[] actual = [.. start];
            for (int j = 0; j < 20; j++)
            {
                kernel.AccumulateScaled(values.AsSpan(j * length, length), scales[j], actual);
            }

            Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), actual.Select(BitConverter.SingleToInt32Bits));
        }
    }

    // Every non-NaN half through the vector value sum: 0 + 1 * h, the same bits as the scalar expression.
    [Fact]
    public void Accumulate_scaled_converts_every_half_exactly()
    {
        VectorHalfMatrixKernel vector = Vector();
        Half[] all = [.. Enumerable.Range(0, 0x10000).Select(b => BitConverter.UInt16BitsToHalf((ushort)b)).Where(h => !Half.IsNaN(h))];
        float[] actual = new float[all.Length];
        vector.AccumulateScaled(all, 1f, actual);
        for (int i = 0; i < all.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(0f + (1f * (float)all[i])) == BitConverter.SingleToInt32Bits(actual[i]), $"half 0x{BitConverter.HalfToUInt16Bits(all[i]):X4}");
        }
    }
}

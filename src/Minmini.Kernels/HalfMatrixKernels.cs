using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Minmini.Kernels;

/// <summary>
/// Multiplies half-precision rows by float activations: the output head, whose weights are the tied token embedding
/// (decision 51), and attention's scores and value sums over the half-precision key/value cache (decision 62). Float sums depend on their order, so the order is part of this contract and every
/// implementation follows it exactly, making the results bit-identical on every CPU:
/// element i of a row is added to lane i mod <see cref="Lanes"/>, each product and each sum rounded to float on its own
/// (no fused multiply-add); then the lanes combine as (l + l[16]) for l in 0..15, then (l + l[8]) for 0..7, then
/// (l + l[4]) for 0..3, then (l0 + l2) + (l1 + l3). One instance serves every thread of a model, so implementations
/// keep no mutable state.
/// </summary>
internal interface IHalfMatrixKernel
{
    /// <summary>Lanes in the summation order.</summary>
    const int Lanes = 32;

    /// <summary>Short name for benchmark reports, for example <c>vector128</c>.</summary>
    string Name { get; }

    /// <summary>For each of <paramref name="output"/>.Length rows: output[r] = the ordered sum of row r times x.</summary>
    /// <param name="rows">Rows back to back, x.Length values each; every value finite (refused at load otherwise).</param>
    /// <param name="x">The activations; their length is the row length.</param>
    /// <param name="output">Receives one sum per row.</param>
    void MultiplyRows(ReadOnlySpan<Half> rows, ReadOnlySpan<float> x, Span<float> output);

    /// <summary>
    /// As <see cref="MultiplyRows(ReadOnlySpan{Half}, ReadOnlySpan{float}, Span{float})"/>, with row r starting at
    /// <c>r * stride</c>: one key/value head's keys, which sit one cache width apart (decision 62). Same order, same bits.
    /// </summary>
    /// <param name="rows">Row r is rows[(r * stride)..][..x.Length]; at least (rows - 1) * stride + x.Length values.
    /// Results are bit-identical across implementations for finite values (a NaN's sign may differ, as for the head).</param>
    /// <param name="stride">Distance between row starts, at least x.Length.</param>
    /// <param name="x">The activations; their length is the row length.</param>
    /// <param name="output">Receives one sum per row.</param>
    void MultiplyRows(ReadOnlySpan<Half> rows, int stride, ReadOnlySpan<float> x, Span<float> output);

    /// <summary>
    /// output[d] = output[d] + scale * row[d] for every d, the product and the sum each rounded to float on its own:
    /// attention's value sum, one cache row at a time (decision 62). Element-wise, so every implementation gives the
    /// bits of that expression.
    /// </summary>
    /// <param name="row">One value row; its length is the output's.</param>
    /// <param name="scale">The row's attention probability.</param>
    /// <param name="output">The running sums, updated in place.</param>
    void AccumulateScaled(ReadOnlySpan<Half> row, float scale, Span<float> output);
}

/// <summary>Shared argument checks, so both implementations reject the same inputs.</summary>
internal static class HalfMatrixArguments
{
    public static void Check(ReadOnlySpan<Half> rows, ReadOnlySpan<float> x, int rowCount)
    {
        if (x.IsEmpty)
        {
            throw new ArgumentException("The row length must be positive.", nameof(x));
        }

        if ((long)rowCount * x.Length != rows.Length)
        {
            throw new ArgumentException($"{rowCount} rows of {x.Length} values need {(long)rowCount * x.Length} values, not {rows.Length}.", nameof(rows));
        }
    }

    public static void Check(ReadOnlySpan<Half> rows, int stride, ReadOnlySpan<float> x, int rowCount)
    {
        if (x.IsEmpty)
        {
            throw new ArgumentException("The row length must be positive.", nameof(x));
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(stride, x.Length);

        // In long arithmetic: rows and stride come from the cache's shape, which Minmini.Gguf caps, but the check must
        // not wrap whatever its inputs.
        long needed = rowCount == 0 ? 0 : ((long)(rowCount - 1) * stride) + x.Length;
        if (rows.Length < needed)
        {
            throw new ArgumentException($"{rowCount} rows of {x.Length} values, {stride} apart, need {needed} values, not {rows.Length}.", nameof(rows));
        }
    }

    public static void Check(ReadOnlySpan<Half> row, ReadOnlySpan<float> output)
    {
        if (row.Length != output.Length)
        {
            throw new ArgumentException($"A row of {row.Length} values cannot update {output.Length} sums.", nameof(row));
        }
    }
}

/// <summary>
/// The plain C# head kernel: the definition of the summation order, and the fallback on CPUs without 128-bit vectors
/// (or with them switched off by the runtime's knobs). Removing it would leave those CPUs with no head kernel.
/// </summary>
internal sealed class ScalarHalfMatrixKernel : IHalfMatrixKernel
{
    /// <inheritdoc />
    public string Name => "scalar";

    /// <inheritdoc />
    public void MultiplyRows(ReadOnlySpan<Half> rows, ReadOnlySpan<float> x, Span<float> output)
    {
        HalfMatrixArguments.Check(rows, x, output.Length);
        Rows(rows, x.Length, x, output);
    }

    /// <inheritdoc />
    public void MultiplyRows(ReadOnlySpan<Half> rows, int stride, ReadOnlySpan<float> x, Span<float> output)
    {
        HalfMatrixArguments.Check(rows, stride, x, output.Length);
        Rows(rows, stride, x, output);
    }

    /// <inheritdoc />
    public void AccumulateScaled(ReadOnlySpan<Half> row, float scale, Span<float> output)
    {
        HalfMatrixArguments.Check(row, output);
        for (int d = 0; d < row.Length; d++)
        {
            output[d] += scale * (float)row[d];
        }
    }

    private static void Rows(ReadOnlySpan<Half> rows, int stride, ReadOnlySpan<float> x, Span<float> output)
    {
        Span<float> lanes = stackalloc float[IHalfMatrixKernel.Lanes];
        for (int r = 0; r < output.Length; r++)
        {
            ReadOnlySpan<Half> row = rows.Slice(r * stride, x.Length);
            lanes.Clear();
            for (int i = 0; i < x.Length; i++)
            {
                float product = (float)row[i] * x[i];
                lanes[i % IHalfMatrixKernel.Lanes] += product;
            }

            output[r] = Combine(lanes);
        }
    }

    /// <summary>The fixed combining tree; the vector kernel ends with the same additions.</summary>
    internal static float Combine(Span<float> lanes)
    {
        for (int width = IHalfMatrixKernel.Lanes / 2; width >= 4; width /= 2)
        {
            for (int l = 0; l < width; l++)
            {
                lanes[l] += lanes[l + width];
            }
        }

        return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    }
}

/// <summary>
/// The head kernel on 128-bit vectors: NEON on ARM64, SSE2 on x86-64, through the portable Vector128 API.
/// </summary>
/// <remarks>
/// Couples to: Vector128 hardware acceleration in System.Runtime.Intrinsics (ADR-002 allows intrinsics only in this
/// project) and the lane order in <see cref="IHalfMatrixKernel"/>: eight 4-lane accumulators are lanes 0-3, 4-7, ...,
/// 28-31, and their combination below is the scalar tree written for vectors. Why: the head is about 328 million
/// multiply-adds per token for the official model, the largest single cost once the ternary products use SIMD; and
/// attention, over the half-precision cache, grows with the context until it is larger still (decision 62).
/// Without the scalar fallback: a CPU or runtime without accelerated vectors would have no head kernel.
/// <para>
/// Half to float, exactly and without ever forming a subnormal float, so neither a CPU's slow path for subnormal
/// operands nor a thread's flush-to-zero mode (which native code in the process could set) can change the result
/// (P3 reviews C2-1, S2-1): a normal half is rebased in integer arithmetic (fraction shifted into place, exponent bias
/// raised by 127 - 15 = 112); a subnormal half is its 10-bit fraction, converted to float, times 2^-24, all normal
/// values; an infinity (exponent 31, refused at load as MN1010) is mapped explicitly. The sign bit is then copied.
/// The products and sums that follow are ordinary float arithmetic: like the scalar kernel, they assume the IEEE
/// default mode .NET runs managed code in (limit recorded in ADR-003).
/// </para>
/// </remarks>
internal sealed class VectorHalfMatrixKernel : IHalfMatrixKernel
{
    /// <inheritdoc />
    public string Name => "vector128";

    /// <inheritdoc />
    public void MultiplyRows(ReadOnlySpan<Half> rows, ReadOnlySpan<float> x, Span<float> output)
    {
        HalfMatrixArguments.Check(rows, x, output.Length);
        Rows(rows, x.Length, x, output);
    }

    /// <inheritdoc />
    public void MultiplyRows(ReadOnlySpan<Half> rows, int stride, ReadOnlySpan<float> x, Span<float> output)
    {
        HalfMatrixArguments.Check(rows, stride, x, output.Length);
        Rows(rows, stride, x, output);
    }

    /// <inheritdoc />
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void AccumulateScaled(ReadOnlySpan<Half> row, float scale, Span<float> output)
    {
        HalfMatrixArguments.Check(row, output);
        ReadOnlySpan<ushort> bits = MemoryMarshal.Cast<Half, ushort>(row);
        ref ushort w = ref MemoryMarshal.GetReference(bits);
        ref float o = ref MemoryMarshal.GetReference(output);
        Vector128<float> s = Vector128.Create(scale);
        int whole = row.Length - (row.Length % 8);
        for (int d = 0; d < whole; d += 8)
        {
            Vector128<ushort> h = Vector128.LoadUnsafe(ref w, (nuint)d);
            (Vector128.LoadUnsafe(ref o, (nuint)d) + (s * ToSingle(Vector128.WidenLower(h)))).StoreUnsafe(ref o, (nuint)d);
            (Vector128.LoadUnsafe(ref o, (nuint)(d + 4)) + (s * ToSingle(Vector128.WidenUpper(h)))).StoreUnsafe(ref o, (nuint)(d + 4));
        }

        for (int d = whole; d < row.Length; d++)
        {
            output[d] += scale * (float)row[d];
        }
    }

    private static void Rows(ReadOnlySpan<Half> rows, int stride, ReadOnlySpan<float> x, Span<float> output)
    {
        ReadOnlySpan<ushort> bits = MemoryMarshal.Cast<Half, ushort>(rows);
        for (int r = 0; r < output.Length; r++)
        {
            output[r] = Row(bits.Slice(r * stride, x.Length), x);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Row(ReadOnlySpan<ushort> row, ReadOnlySpan<float> x)
    {
        ref ushort w = ref MemoryMarshal.GetReference(row);
        ref float a = ref MemoryMarshal.GetReference(x);
        Vector128<float> s0 = default, s1 = default, s2 = default, s3 = default, s4 = default, s5 = default, s6 = default, s7 = default;
        int whole = x.Length - (x.Length % IHalfMatrixKernel.Lanes);
        for (int i = 0; i < whole; i += IHalfMatrixKernel.Lanes)
        {
            Vector128<ushort> h0 = Vector128.LoadUnsafe(ref w, (nuint)i);
            Vector128<ushort> h1 = Vector128.LoadUnsafe(ref w, (nuint)(i + 8));
            Vector128<ushort> h2 = Vector128.LoadUnsafe(ref w, (nuint)(i + 16));
            Vector128<ushort> h3 = Vector128.LoadUnsafe(ref w, (nuint)(i + 24));
            s0 += ToSingle(Vector128.WidenLower(h0)) * Vector128.LoadUnsafe(ref a, (nuint)i);
            s1 += ToSingle(Vector128.WidenUpper(h0)) * Vector128.LoadUnsafe(ref a, (nuint)(i + 4));
            s2 += ToSingle(Vector128.WidenLower(h1)) * Vector128.LoadUnsafe(ref a, (nuint)(i + 8));
            s3 += ToSingle(Vector128.WidenUpper(h1)) * Vector128.LoadUnsafe(ref a, (nuint)(i + 12));
            s4 += ToSingle(Vector128.WidenLower(h2)) * Vector128.LoadUnsafe(ref a, (nuint)(i + 16));
            s5 += ToSingle(Vector128.WidenUpper(h2)) * Vector128.LoadUnsafe(ref a, (nuint)(i + 20));
            s6 += ToSingle(Vector128.WidenLower(h3)) * Vector128.LoadUnsafe(ref a, (nuint)(i + 24));
            s7 += ToSingle(Vector128.WidenUpper(h3)) * Vector128.LoadUnsafe(ref a, (nuint)(i + 28));
        }

        if (whole == x.Length)
        {
            // The scalar tree on whole vectors: width 16 adds s(k) and s(k + 4), width 8 adds the results two apart,
            // width 4 adds the last two; then the four remaining lanes as (0 + 2) + (1 + 3).
            Vector128<float> t = ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7));
            return (t[0] + t[2]) + (t[1] + t[3]);
        }

        // A row that is not a whole number of steps: the remaining elements continue their lanes in order.
        Span<float> lanes = stackalloc float[IHalfMatrixKernel.Lanes];
        s0.CopyTo(lanes);
        s1.CopyTo(lanes[4..]);
        s2.CopyTo(lanes[8..]);
        s3.CopyTo(lanes[12..]);
        s4.CopyTo(lanes[16..]);
        s5.CopyTo(lanes[20..]);
        s6.CopyTo(lanes[24..]);
        s7.CopyTo(lanes[28..]);
        for (int i = whole; i < x.Length; i++)
        {
            float product = (float)BitConverter.UInt16BitsToHalf(row[i]) * x[i];
            lanes[i % IHalfMatrixKernel.Lanes] += product;
        }

        return ScalarHalfMatrixKernel.Combine(lanes);
    }

    // 2^-24, the value of one unit of a subnormal half's fraction; exact, being a power of two. A constant, not a static
    // field: reading a static field in the loop made the JIT check class initialisation there and spill every vector.
    private const float TwoToMinus24 = 1f / 16_777_216f;

    // Four halves (zero-extended to 32 bits) to four floats, exactly (see remarks). Inlined: as a call it spilled every
    // accumulator around eight calls per 32 values, which cost more than the arithmetic. Classified by the magnitude
    // alone, which saves masking out the exponent and fraction (13 vector operations per four values instead of 17):
    // magnitudes below 0x400 are subnormal (or zero), and from 0x7C00 on infinite (or NaN). The subnormal conversion
    // is computed for every lane but kept only where it applies; for the others it is a normal float too, so no
    // subnormal is ever formed.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> ToSingle(Vector128<uint> h)
    {
        Vector128<uint> magnitude = h & Vector128.Create(0x7FFFu);
        Vector128<uint> shifted = magnitude << 13;
        Vector128<uint> normal = shifted + Vector128.Create(112u << 23);
        Vector128<uint> subnormal = (Vector128.ConvertToSingle(magnitude.AsInt32()) * Vector128.Create(TwoToMinus24)).AsUInt32();
        Vector128<uint> result = Vector128.ConditionalSelect(Vector128.LessThan(magnitude, Vector128.Create(0x0400u)), subnormal, normal);
        result = Vector128.ConditionalSelect(Vector128.GreaterThanOrEqual(magnitude, Vector128.Create(0x7C00u)), shifted | Vector128.Create(0x7F800000u), result);
        return (result | ((h ^ magnitude) << 16)).AsSingle();
    }
}

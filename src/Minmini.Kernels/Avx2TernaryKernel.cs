using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Minmini.Gguf;

namespace Minmini.Kernels;

/// <summary>x86-64 AVX2 kernel (P3-T03): equals the scalar kernel bit for bit.</summary>
/// <remarks>
/// Couples to: the Avx2 intrinsics in System.Runtime.Intrinsics.X86, and the I2_S byte layout (byte k of a 32-byte
/// block holds weights k, k + 32, k + 64 and k + 96 in bits 7-6, 5-4, 3-2 and 1-0). Why: a matrix-vector product over
/// packed 2-bit weights is the whole cost of generation, and only vector instructions unpack and multiply 32 weights at
/// a time. Without the scalar fallback: a CPU without AVX2 (any ARM64 one, older x86-64) would have no kernel.
/// Selection checks <see cref="CpuFeatures"/> first; calling this on other CPUs throws PlatformNotSupportedException.
/// <para>
/// The multiply-add instruction (vpmaddubsw) needs one unsigned operand, so it multiplies the unsigned 2-bit code
/// (0, 1 or 2) rather than the digit (code - 1), and the row result is sum(code * x) - sum(x), with sum(x) computed
/// once per call because every row shares the activations. Bounds: vpmaddubsw adds two products of at most 3 * 128 in
/// size (384; code 3 cannot occur in a validated model but is still bounded), at most 768, so it never saturates; four
/// of those per 16-bit lane per block total at most 3,072, inside a short. In 32 bits, sum(code * x) can exceed
/// int.MaxValue for rows longer than int.MaxValue / 256 = 8,388,607 weights, but every 32-bit addition and the final
/// subtraction are exact modulo 2^32 (C# integer arithmetic is unchecked here), and the true result lies within the
/// scalar kernel's bound (128 * <see cref="ScalarTernaryKernel.MaxRowLength"/> &lt; int.MaxValue), so the wrapped
/// value is that result exactly. The test at <see cref="ScalarTernaryKernel.MaxRowLength"/> exercises this wrap.
/// </para>
/// </remarks>
internal sealed class Avx2TernaryKernel : ITernaryKernel
{
    /// <inheritdoc />
    public string Name => "avx2";

    /// <inheritdoc />
    public void MultiplyRows(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, Span<int> output)
    {
        TernaryKernelArguments.Check(packedRows, activations, output.Length, ScalarTernaryKernel.MaxRowLength);
        int rowBytes = activations.Length / 4;
        ref byte packed = ref MemoryMarshal.GetReference(packedRows);
        ref sbyte x = ref MemoryMarshal.GetReference(activations);
        int activationSum = Sum(activations);
        for (int r = 0; r < output.Length; r++)
        {
            output[r] = unchecked(CodeDot(ref Unsafe.Add(ref packed, (nint)r * rowBytes), ref x, rowBytes) - activationSum);
        }
    }

    /// <inheritdoc />
    public void MultiplyRowsBatch(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, int tokens, Span<int> output)
    {
        int rowLength = TernaryKernelArguments.CheckBatch(packedRows, activations, tokens, output.Length, ScalarTernaryKernel.MaxRowLength);
        int rowBytes = rowLength / 4;

        // sum(x) per token, once per call. Batches are small (decision 52); a larger one allocates rather than
        // overflowing the stack.
        Span<int> activationSums = tokens <= MaxStackTokens ? stackalloc int[MaxStackTokens] : new int[tokens];
        for (int t = 0; t < tokens; t++)
        {
            activationSums[t] = Sum(activations.Slice(t * rowLength, rowLength));
        }

        ref byte packed = ref MemoryMarshal.GetReference(packedRows);
        ref sbyte x = ref MemoryMarshal.GetReference(activations);
        for (int r = 0; r < output.Length / tokens; r++)
        {
            ref byte row = ref Unsafe.Add(ref packed, (nint)r * rowBytes);
            Span<int> sums = output.Slice(r * tokens, tokens);
            for (int t = 0; t < tokens; t += TileTokens)
            {
                Tile(ref row, ref x, rowLength, t, tokens, sums);
            }

            for (int t = 0; t < tokens; t++)
            {
                sums[t] = unchecked(sums[t] - activationSums[t]);
            }
        }
    }

    private const int MaxStackTokens = 64;

    // Tokens sharing one unpacking of each block, one accumulator each.
    private const int TileTokens = 4;

    // sum(code * x) for tokens first to first + 3 of one row, modulo 2^32. A tile past the last token repeats the last
    // token's activations, so every load stays inside the activations; those sums are computed and dropped.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tile(ref byte row, ref sbyte x, int rowLength, int first, int tokens, Span<int> sums)
    {
        ref sbyte x0 = ref Unsafe.Add(ref x, (nint)first * rowLength);
        ref sbyte x1 = ref Unsafe.Add(ref x, (nint)Math.Min(first + 1, tokens - 1) * rowLength);
        ref sbyte x2 = ref Unsafe.Add(ref x, (nint)Math.Min(first + 2, tokens - 1) * rowLength);
        ref sbyte x3 = ref Unsafe.Add(ref x, (nint)Math.Min(first + 3, tokens - 1) * rowLength);
        Vector256<int> sum0 = Vector256<int>.Zero, sum1 = Vector256<int>.Zero, sum2 = Vector256<int>.Zero, sum3 = Vector256<int>.Zero;
        Vector256<byte> mask = Vector256.Create((byte)3);
        int rowBytes = rowLength / 4;
        for (int b = 0; b < rowBytes; b += I2SWeights.BlockBytes)
        {
            nint at = (nint)b * 4;
            Vector256<byte> bytes = Vector256.LoadUnsafe(ref row, (nuint)b);
            Vector256<byte> c0 = Avx2.And(Avx2.ShiftRightLogical(bytes.AsInt16(), 6).AsByte(), mask);
            Vector256<byte> c1 = Avx2.And(Avx2.ShiftRightLogical(bytes.AsInt16(), 4).AsByte(), mask);
            Vector256<byte> c2 = Avx2.And(Avx2.ShiftRightLogical(bytes.AsInt16(), 2).AsByte(), mask);
            Vector256<byte> c3 = Avx2.And(bytes, mask);
            sum0 = Block(sum0, ref Unsafe.Add(ref x0, at), c0, c1, c2, c3);
            sum1 = Block(sum1, ref Unsafe.Add(ref x1, at), c0, c1, c2, c3);
            sum2 = Block(sum2, ref Unsafe.Add(ref x2, at), c0, c1, c2, c3);
            sum3 = Block(sum3, ref Unsafe.Add(ref x3, at), c0, c1, c2, c3);
        }

        int count = Math.Min(TileTokens, tokens - first);
        sums[first] = Vector256.Sum(sum0);
        if (count > 1)
        {
            sums[first + 1] = Vector256.Sum(sum1);
        }

        if (count > 2)
        {
            sums[first + 2] = Vector256.Sum(sum2);
        }

        if (count > 3)
        {
            sums[first + 3] = Vector256.Sum(sum3);
        }
    }

    // One block of one token, with the bounds of CodeDot: the 16-bit pair sums stay at most 3,072 in size.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Block(Vector256<int> sum, ref sbyte x, Vector256<byte> c0, Vector256<byte> c1, Vector256<byte> c2, Vector256<byte> c3)
    {
        Vector256<short> pairs = Avx2.MultiplyAddAdjacent(c0, Vector256.LoadUnsafe(ref x));
        pairs = Avx2.Add(pairs, Avx2.MultiplyAddAdjacent(c1, Vector256.LoadUnsafe(ref x, 32)));
        pairs = Avx2.Add(pairs, Avx2.MultiplyAddAdjacent(c2, Vector256.LoadUnsafe(ref x, 64)));
        pairs = Avx2.Add(pairs, Avx2.MultiplyAddAdjacent(c3, Vector256.LoadUnsafe(ref x, 96)));
        return Avx2.Add(sum, Avx2.MultiplyAddAdjacent(pairs, Vector256.Create((short)1)));
    }

    // sum(code * x) over one row, modulo 2^32.
    // Compiled fully optimised at once rather than through tiering: nearly all generation time is spent here. In one
    // 3-run smoke bench on the M3 Max (19 Nov, not an ADR-003 result) the first shape timed ran about four times
    // slower without it. It also gives up dynamic PGO for this method; the ADR-003 runs decide whether to keep it.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int CodeDot(ref byte row, ref sbyte x, int rowBytes)
    {
        Vector256<int> sum = Vector256<int>.Zero;
        Vector256<byte> mask = Vector256.Create((byte)3);
        Vector256<short> ones = Vector256.Create((short)1);
        for (int b = 0; b < rowBytes; b += I2SWeights.BlockBytes)
        {
            ref sbyte block = ref Unsafe.Add(ref x, (nint)b * 4);
            Vector256<byte> bytes = Vector256.LoadUnsafe(ref row, (nuint)b);

            // A 16-bit shift moves bits across the byte boundary, but the mask keeps only the two bits that came from
            // the byte itself.
            Vector256<short> pairs = Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(bytes.AsInt16(), 6).AsByte(), mask), Vector256.LoadUnsafe(ref block));
            pairs = Avx2.Add(pairs, Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(bytes.AsInt16(), 4).AsByte(), mask), Vector256.LoadUnsafe(ref block, 32)));
            pairs = Avx2.Add(pairs, Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(bytes.AsInt16(), 2).AsByte(), mask), Vector256.LoadUnsafe(ref block, 64)));
            pairs = Avx2.Add(pairs, Avx2.MultiplyAddAdjacent(Avx2.And(bytes, mask), Vector256.LoadUnsafe(ref block, 96)));
            sum = Avx2.Add(sum, Avx2.MultiplyAddAdjacent(pairs, ones));
        }

        return Vector256.Sum(sum);
    }

    // At most 128 * MaxRowLength in size: exact in 32 bits.
    private static int Sum(ReadOnlySpan<sbyte> x)
    {
        int sum = 0;
        foreach (sbyte value in x)
        {
            sum += value;
        }

        return sum;
    }
}

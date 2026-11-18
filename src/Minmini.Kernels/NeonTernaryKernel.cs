using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using Minmini.Gguf;

namespace Minmini.Kernels;

/// <summary>
/// ARM64 NEON kernels (P3-T02): <c>neon-dot</c> with the ARMv8.2 dot-product instruction (SDOT), and <c>neon</c>
/// with widening multiplies for cores without it, such as the Cortex-A72. Both equal the scalar kernel bit for bit.
/// </summary>
/// <remarks>
/// Couples to: the AdvSimd and Dp intrinsics in System.Runtime.Intrinsics.Arm, and the I2_S byte layout (byte k of a
/// 32-byte block holds weights k, k + 32, k + 64 and k + 96 in bits 7-6, 5-4, 3-2 and 1-0). Why: a matrix-vector
/// product over packed 2-bit weights is the whole cost of generation, and only vector instructions unpack and multiply
/// 16 weights at a time. Without the scalar fallback: a CPU without NEON (any x86-64 one) would have no kernel.
/// Selection checks <see cref="CpuFeatures"/> first; calling these on other CPUs throws PlatformNotSupportedException.
/// <para>
/// Each 16-byte half of a block is unpacked into four vectors of 2-bit codes, one per bit pair, and code - 1 gives the
/// digit -1, 0 or +1 as a signed byte. Digit times activation is at most 1 * 128 in size, exactly as in the scalar
/// kernel, and every lane of an accumulator sums a subset of the row's products, so no lane and no total can exceed
/// the scalar kernel's bound of 128 * <see cref="ScalarTernaryKernel.MaxRowLength"/> = 2,147,483,520 &lt; int.MaxValue.
/// Integer sums are exact in any order, which is why the result is bit-identical to scalar.
/// </para>
/// </remarks>
internal sealed class NeonTernaryKernel(bool dotProduct) : ITernaryKernel
{
    // Readonly: one instance serves every thread of a model (ITernaryKernel).
    private readonly bool _dotProduct = dotProduct;

    /// <inheritdoc />
    public string Name => _dotProduct ? "neon-dot" : "neon";

    /// <inheritdoc />
    public void MultiplyRows(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, Span<int> output)
    {
        TernaryKernelArguments.Check(packedRows, activations, output.Length, ScalarTernaryKernel.MaxRowLength);
        int rowBytes = activations.Length / 4;
        ref byte packed = ref MemoryMarshal.GetReference(packedRows);
        ref sbyte x = ref MemoryMarshal.GetReference(activations);
        for (int r = 0; r < output.Length; r++)
        {
            ref byte row = ref Unsafe.Add(ref packed, (nint)r * rowBytes);
            output[r] = _dotProduct ? RowDot(ref row, ref x, rowBytes) : RowWidening(ref row, ref x, rowBytes);
        }
    }

    // Compiled fully optimised at once rather than through tiering: nearly all generation time is spent here. In one
    // 3-run smoke bench on the M3 Max (19 Nov, not an ADR-003 result) the first shape timed ran about four times
    // slower without it. It also gives up dynamic PGO for this method; the ADR-003 runs decide whether to keep it.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int RowDot(ref byte row, ref sbyte x, int rowBytes)
    {
        // One accumulator per bit pair, so the dot products do not wait on each other. Each still sums a subset of the
        // row's products, inside the bound in the remarks.
        Vector128<int> sum0 = Vector128<int>.Zero, sum1 = Vector128<int>.Zero, sum2 = Vector128<int>.Zero, sum3 = Vector128<int>.Zero;
        for (int b = 0; b < rowBytes; b += I2SWeights.BlockBytes)
        {
            ref sbyte block = ref Unsafe.Add(ref x, (nint)b * 4);
            Vector128<byte> low = Vector128.LoadUnsafe(ref row, (nuint)b);
            Vector128<byte> high = Vector128.LoadUnsafe(ref row, (nuint)(b + 16));
            sum0 = Dp.DotProduct(sum0, Digits(AdvSimd.ShiftRightLogical(low, 6)), Vector128.LoadUnsafe(ref block));
            sum1 = Dp.DotProduct(sum1, Digits(AdvSimd.ShiftRightLogical(low, 4)), Vector128.LoadUnsafe(ref block, 32));
            sum2 = Dp.DotProduct(sum2, Digits(AdvSimd.ShiftRightLogical(low, 2)), Vector128.LoadUnsafe(ref block, 64));
            sum3 = Dp.DotProduct(sum3, Digits(low), Vector128.LoadUnsafe(ref block, 96));
            sum0 = Dp.DotProduct(sum0, Digits(AdvSimd.ShiftRightLogical(high, 6)), Vector128.LoadUnsafe(ref block, 16));
            sum1 = Dp.DotProduct(sum1, Digits(AdvSimd.ShiftRightLogical(high, 4)), Vector128.LoadUnsafe(ref block, 48));
            sum2 = Dp.DotProduct(sum2, Digits(AdvSimd.ShiftRightLogical(high, 2)), Vector128.LoadUnsafe(ref block, 80));
            sum3 = Dp.DotProduct(sum3, Digits(high), Vector128.LoadUnsafe(ref block, 112));
        }

        return Vector128.Sum((sum0 + sum1) + (sum2 + sum3));
    }

    // Without SDOT: products widen to 16 bits and are summed per block in 16-bit lanes before widening to 32. Each
    // 16-bit lane takes 16 products of at most 128 in size per block: at most 2,048, far inside a short.
    // Compiled fully optimised at once rather than through tiering: nearly all generation time is spent here. In one
    // 3-run smoke bench on the M3 Max (19 Nov, not an ADR-003 result) the first shape timed ran about four times
    // slower without it. It also gives up dynamic PGO for this method; the ADR-003 runs decide whether to keep it.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int RowWidening(ref byte row, ref sbyte x, int rowBytes)
    {
        Vector128<int> sum = Vector128<int>.Zero;
        for (int b = 0; b < rowBytes; b += I2SWeights.BlockBytes)
        {
            ref sbyte block = ref Unsafe.Add(ref x, (nint)b * 4);
            Vector128<short> blockSum = Vector128<short>.Zero;
            for (int half = 0; half < 32; half += 16)
            {
                Vector128<byte> bytes = Vector128.LoadUnsafe(ref row, (nuint)(b + half));
                blockSum = Widening(blockSum, Digits(AdvSimd.ShiftRightLogical(bytes, 6)), Vector128.LoadUnsafe(ref block, (nuint)half));
                blockSum = Widening(blockSum, Digits(AdvSimd.ShiftRightLogical(bytes, 4)), Vector128.LoadUnsafe(ref block, (nuint)(32 + half)));
                blockSum = Widening(blockSum, Digits(AdvSimd.ShiftRightLogical(bytes, 2)), Vector128.LoadUnsafe(ref block, (nuint)(64 + half)));
                blockSum = Widening(blockSum, Digits(bytes), Vector128.LoadUnsafe(ref block, (nuint)(96 + half)));
            }

            sum = AdvSimd.AddPairwiseWideningAndAdd(sum, blockSum);
        }

        return Vector128.Sum(sum);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<short> Widening(Vector128<short> sum, Vector128<sbyte> digits, Vector128<sbyte> x) =>
        AdvSimd.MultiplyWideningUpperAndAdd(AdvSimd.MultiplyWideningLowerAndAdd(sum, digits.GetLower(), x.GetLower()), digits, x);

    // The low two bits of each byte, minus 1: the ternary digit as a signed byte.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<sbyte> Digits(Vector128<byte> shifted) =>
        AdvSimd.Subtract(AdvSimd.And(shifted, Vector128.Create((byte)3)), Vector128.Create((byte)1)).AsSByte();
}

using Minmini.Gguf;

namespace Minmini.Kernels;

/// <summary>
/// The reference kernel: plain C#, no intrinsics, runs on every CPU. SIMD kernels are tested against it, and it is
/// the fallback when no SIMD kernel suits the CPU, so removing it would leave such CPUs with no kernel at all.
/// </summary>
/// <remarks>
/// Sums are exact in 32 bits (decision 22). Bound: |weight * activation| is at most 1 * 128, so a row of at most
/// <see cref="MaxRowLength"/> weights sums to at most 128 * 16,777,215 = 2,147,483,520, which is below
/// int.MaxValue (2,147,483,647). The reference's x86 kernel uses 16-bit partial sums that can wrap at extreme
/// activations; this kernel deliberately does not reproduce that.
/// </remarks>
internal sealed class ScalarTernaryKernel : ITernaryKernel
{
    /// <summary>Longest row whose dot product cannot overflow a 32-bit sum: int.MaxValue / 128.</summary>
    public const int MaxRowLength = int.MaxValue / 128;

    /// <inheritdoc />
    public string Name => "scalar";

    /// <inheritdoc />
    public void MultiplyRows(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, Span<int> output)
    {
        TernaryKernelArguments.Check(packedRows, activations, output.Length, MaxRowLength);
        int rowBytes = activations.Length / 4;
        for (int r = 0; r < output.Length; r++)
        {
            output[r] = Row(packedRows.Slice(r * rowBytes, rowBytes), activations);
        }
    }

    /// <inheritdoc />
    public void MultiplyRowsBatch(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, int tokens, Span<int> output)
    {
        int rowLength = TernaryKernelArguments.CheckBatch(packedRows, activations, tokens, output.Length, MaxRowLength);
        int rowBytes = rowLength / 4;
        for (int r = 0; r < output.Length / tokens; r++)
        {
            ReadOnlySpan<byte> row = packedRows.Slice(r * rowBytes, rowBytes);
            for (int t = 0; t < tokens; t++)
            {
                output[(r * tokens) + t] = Row(row, activations.Slice(t * rowLength, rowLength));
            }
        }
    }

    private static int Row(ReadOnlySpan<byte> row, ReadOnlySpan<sbyte> activations)
    {
        int sum = 0;
        for (int block = 0; block < activations.Length / I2SWeights.BlockElements; block++)
        {
            ReadOnlySpan<byte> bytes = row.Slice(block * I2SWeights.BlockBytes, I2SWeights.BlockBytes);
            ReadOnlySpan<sbyte> x = activations.Slice(block * I2SWeights.BlockElements, I2SWeights.BlockElements);

            // Byte k holds weights k, k + 32, k + 64 and k + 96 in bits 7-6, 5-4, 3-2 and 1-0; code - 1 is the digit.
            for (int k = 0; k < I2SWeights.BlockBytes; k++)
            {
                int b = bytes[k];
                sum += (((b >> 6) & 3) - 1) * x[k];
                sum += (((b >> 4) & 3) - 1) * x[k + 32];
                sum += (((b >> 2) & 3) - 1) * x[k + 64];
                sum += ((b & 3) - 1) * x[k + 96];
            }
        }

        return sum;
    }
}

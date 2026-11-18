using Minmini.Gguf;

namespace Minmini.Kernels;

/// <summary>Argument checks shared by every kernel, so they all reject the same inputs.</summary>
internal static class TernaryKernelArguments
{
    public static void Check(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, int rowCount, int maxRowLength)
    {
        int rowLength = activations.Length;
        if (rowLength == 0 || rowLength % I2SWeights.BlockElements != 0)
        {
            throw new ArgumentException($"The row length {rowLength} must be a positive multiple of {I2SWeights.BlockElements}.", nameof(activations));
        }

        if (rowLength > maxRowLength)
        {
            throw new ArgumentException($"The row length {rowLength} exceeds {maxRowLength}, the longest whose sum cannot overflow.", nameof(activations));
        }

        if ((long)rowCount * (rowLength / 4) != packedRows.Length)
        {
            throw new ArgumentException($"{rowCount} rows of {rowLength} weights need {(long)rowCount * (rowLength / 4)} packed bytes, not {packedRows.Length}.", nameof(packedRows));
        }
    }
}

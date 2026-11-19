namespace Minmini.Kernels;

/// <summary>
/// Multiplies I2_S ternary weight rows by int8 activations, producing exact integer dot products. Every
/// implementation (scalar, NEON, AVX2) must return the same integers for the same input, bit for bit. One instance
/// serves a whole model and is called from several threads at once on different row ranges (P3-T05), so an
/// implementation must keep no mutable state.
/// </summary>
internal interface ITernaryKernel
{
    /// <summary>Short name for logs and benchmark reports, for example <c>scalar</c>.</summary>
    string Name { get; }

    /// <summary>
    /// For each of <paramref name="output"/>.Length rows: output[r] = sum over c of weight[r, c] * activations[c], where
    /// weight[r, c] is the ternary digit -1, 0 or +1.
    /// </summary>
    /// <param name="packedRows">
    /// Packed I2_S rows back to back, rowLength / 4 bytes each, without the scale block. Every 2-bit code must be 0, 1
    /// or 2; codes are validated once when the model is loaded, not here.
    /// </param>
    /// <param name="activations">One quantized activation per column; its length is the row length.</param>
    /// <param name="output">Receives one exact dot product per row.</param>
    void MultiplyRows(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, Span<int> output);

    /// <summary>
    /// The same products for several tokens at once (decision 52): each row is read once and multiplied with every
    /// token's activations. output[r * tokens + t] equals what <see cref="MultiplyRows"/> gives for row r and token t,
    /// exactly; integer sums are exact in any order, and each token's sum has the single-token bound.
    /// </summary>
    /// <param name="packedRows">As for <see cref="MultiplyRows"/>.</param>
    /// <param name="activations"><paramref name="tokens"/> activation vectors back to back, one row length each.</param>
    /// <param name="tokens">Tokens in the batch, at least 1.</param>
    /// <param name="output">Rows times tokens, row-major, so a range of rows is one contiguous slice.</param>
    void MultiplyRowsBatch(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, int tokens, Span<int> output);
}

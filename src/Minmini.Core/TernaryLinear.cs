using Minmini.Gguf;
using Minmini.Kernels;

namespace Minmini;

/// <summary>
/// One I2_S weight matrix, copied out of the model file and validated once: output = W x, where each input row is
/// quantized to int8, multiplied exactly by the kernel, and rescaled by the activation and weight scales.
/// </summary>
internal sealed class TernaryLinear
{
    // The tensor's bytes as read: packed rows, then the 32-byte scale block.
    private readonly byte[] _bytes;
    private readonly int _packedLength;
    private readonly float _scale;

    private TernaryLinear(byte[] bytes, float scale, int inputs, int outputs)
    {
        _bytes = bytes;
        _packedLength = bytes.Length - TensorInfo.I2SScaleBlockBytes;
        _scale = scale;
        Inputs = inputs;
        Outputs = outputs;
    }

    public int Inputs { get; }

    public int Outputs { get; }

    /// <summary>Packed rows, for tests that check the arithmetic independently.</summary>
    internal ReadOnlySpan<byte> Packed => _bytes.AsSpan(0, _packedLength);

    /// <summary>The tensor's weight scale.</summary>
    internal float Scale => _scale;

    /// <summary>
    /// Takes ownership of a tensor's bytes as read from the file, reads its scale and checks every code; MN1010 on
    /// invalid data.
    /// </summary>
    public static TernaryLinear FromTensor(TensorInfo tensor, byte[] bytes)
    {
        float scale = I2SWeights.ReadScale(bytes, tensor.Name);
        I2SWeights.ValidateCodes(bytes.AsSpan(0, bytes.Length - TensorInfo.I2SScaleBlockBytes), tensor.Name);
        return new TernaryLinear(bytes, scale, (int)tensor.Shape[0], (int)tensor.Shape[1]);
    }

    /// <summary>Computes output = W input. <paramref name="quantized"/> and <paramref name="dots"/> are scratch space.</summary>
    public void Apply(ITernaryKernel kernel, ReadOnlySpan<float> input, Span<float> output, Span<sbyte> quantized, Span<int> dots)
    {
        float activationScale = Quantize(input, quantized);
        ApplyRows(kernel, quantized[..Inputs], activationScale, 0, Outputs, output, dots);
    }

    /// <summary>Quantizes the input into <paramref name="quantized"/> and returns its scale: the first step of
    /// <see cref="Apply"/>, done once before rows are split across threads.</summary>
    public float Quantize(ReadOnlySpan<float> input, Span<sbyte> quantized) => ActivationQuantizer.Quantize(input, quantized[..Inputs]);

    /// <summary>
    /// Rows <paramref name="start"/> to <paramref name="end"/> (exclusive) of <see cref="Apply"/>, for the quantized
    /// input <paramref name="quantized"/>. Each row's arithmetic is the same however the rows are split (P3-T05).
    /// </summary>
    public void ApplyRows(ITernaryKernel kernel, ReadOnlySpan<sbyte> quantized, float activationScale, int start, int end, Span<float> output, Span<int> dots)
    {
        int rowBytes = Inputs / 4;
        Span<int> d = dots[start..end];
        kernel.MultiplyRows(Packed.Slice(start * rowBytes, (end - start) * rowBytes), quantized, d);
        for (int r = start; r < end; r++)
        {
            output[r] = ActivationQuantizer.Rescale(dots[r], activationScale, _scale);
        }
    }

    /// <summary>
    /// Rows <paramref name="start"/> to <paramref name="end"/> for <paramref name="tokens"/> tokens at once (decision
    /// 52): <paramref name="quantized"/> holds each token's input back to back, <paramref name="output"/> receives each
    /// token's output back to back. Every value is computed as <see cref="ApplyRows"/> computes it for that token alone;
    /// one token takes exactly that path. <paramref name="dots"/> needs <see cref="Outputs"/> times tokens values.
    /// </summary>
    public void ApplyRowsBatch(ITernaryKernel kernel, ReadOnlySpan<sbyte> quantized, ReadOnlySpan<float> activationScales, int tokens, int start, int end, Span<float> output, Span<int> dots)
    {
        if (tokens == 1)
        {
            ApplyRows(kernel, quantized[..Inputs], activationScales[0], start, end, output[..Outputs], dots);
            return;
        }

        int rowBytes = Inputs / 4;
        Span<int> d = dots[(start * tokens)..(end * tokens)];
        kernel.MultiplyRowsBatch(Packed.Slice(start * rowBytes, (end - start) * rowBytes), quantized[..(tokens * Inputs)], tokens, d);
        for (int r = start; r < end; r++)
        {
            for (int t = 0; t < tokens; t++)
            {
                output[(t * Outputs) + r] = ActivationQuantizer.Rescale(d[((r - start) * tokens) + t], activationScales[t], _scale);
            }
        }
    }
}

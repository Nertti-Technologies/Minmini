using Minmini.Gguf;
using Minmini.Kernels;

namespace Minmini.Core;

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
        Span<sbyte> q = quantized[..Inputs];
        Span<int> d = dots[..Outputs];
        float activationScale = ActivationQuantizer.Quantize(input, q);
        kernel.MultiplyRows(Packed, q, d);
        for (int r = 0; r < Outputs; r++)
        {
            output[r] = ActivationQuantizer.Rescale(d[r], activationScale, _scale);
        }
    }
}

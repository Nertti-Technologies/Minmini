using Minmini.Gguf;
using Minmini.Kernels;

namespace Minmini.Core;

/// <summary>
/// One I2_S weight matrix, copied out of the model file and validated once: output = W x, where each input row is
/// quantized to int8, multiplied exactly by the kernel, and rescaled by the activation and weight scales.
/// </summary>
internal sealed class TernaryLinear
{
    private readonly byte[] _packed;
    private readonly float _scale;

    private TernaryLinear(byte[] packed, float scale, int inputs, int outputs)
    {
        _packed = packed;
        _scale = scale;
        Inputs = inputs;
        Outputs = outputs;
    }

    public int Inputs { get; }

    public int Outputs { get; }

    /// <summary>Packed rows, for tests that check the arithmetic independently.</summary>
    internal ReadOnlySpan<byte> Packed => _packed;

    /// <summary>The tensor's weight scale.</summary>
    internal float Scale => _scale;

    /// <summary>Copies the tensor, reads its scale and checks every code; MN1010 on invalid data.</summary>
    public static TernaryLinear Load(IModelFile model, string name)
    {
        TensorInfo tensor = model.GetTensor(name);
        byte[] bytes = new byte[tensor.ByteLength];
        model.CopyTensor(tensor, bytes);
        float scale = I2SWeights.ReadScale(bytes, name);
        byte[] packed = bytes[..^TensorInfo.I2SScaleBlockBytes];
        I2SWeights.ValidateCodes(packed, name);
        return new TernaryLinear(packed, scale, (int)tensor.Shape[0], (int)tensor.Shape[1]);
    }

    /// <summary>Computes output = W input. <paramref name="quantized"/> and <paramref name="dots"/> are scratch space.</summary>
    public void Apply(ITernaryKernel kernel, ReadOnlySpan<float> input, Span<float> output, Span<sbyte> quantized, Span<int> dots)
    {
        Span<sbyte> q = quantized[..Inputs];
        Span<int> d = dots[..Outputs];
        float activationScale = ActivationQuantizer.Quantize(input, q);
        kernel.MultiplyRows(_packed, q, d);
        for (int r = 0; r < Outputs; r++)
        {
            output[r] = ActivationQuantizer.Rescale(d[r], activationScale, _scale);
        }
    }
}

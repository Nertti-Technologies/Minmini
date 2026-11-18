using System.Runtime.InteropServices;
using Minmini.Gguf;

namespace Minmini.Core;

/// <summary>The weights of one transformer block.</summary>
internal sealed record BitNetBlock(
    float[] AttentionNorm,
    TernaryLinear Query,
    TernaryLinear Key,
    TernaryLinear Value,
    float[] AttentionSubNorm,
    TernaryLinear AttentionOutput,
    float[] FeedForwardNorm,
    TernaryLinear Gate,
    TernaryLinear Up,
    float[] FeedForwardSubNorm,
    TernaryLinear Down);

/// <summary>
/// All weights of a BitNet b1.58 model, copied out of a validated model file. The token embedding doubles as the
/// output projection (tied weights).
/// </summary>
internal sealed class BitNetWeights
{
    private BitNetWeights(BitNetHyperparameters hyperparameters, Half[] embedding, BitNetBlock[] blocks, float[] outputNorm)
    {
        Hyperparameters = hyperparameters;
        Embedding = embedding;
        Blocks = blocks;
        OutputNorm = outputNorm;
    }

    public BitNetHyperparameters Hyperparameters { get; }

    /// <summary>Token embedding, one row of EmbeddingLength values per token.</summary>
    public Half[] Embedding { get; }

    public IReadOnlyList<BitNetBlock> Blocks { get; }

    public float[] OutputNorm { get; }

    /// <summary>Copies every tensor out of an open model file (positioned reads).</summary>
    public static BitNetWeights Load(IModelFile model, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        var buffers = new Buffers();
        foreach (TensorInfo tensor in model.Tensors)
        {
            cancellationToken.ThrowIfCancellationRequested();
            model.CopyTensor(tensor, buffers.Destination(tensor));
        }

        return buffers.Build(model.Hyperparameters);
    }

    /// <summary>
    /// Reads every tensor in one pass that hashes the whole file (decision 27), and returns the weights with the
    /// SHA-256 of exactly the bytes they came from.
    /// </summary>
    public static (BitNetWeights Weights, string Sha256) Read(ModelFileReader reader, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reader);
        var buffers = new Buffers();
        string sha256 = reader.ReadTensors(buffers.Destination, cancellationToken);
        return (buffers.Build(reader.Hyperparameters), sha256);
    }

    /// <summary>
    /// Final storage for each tensor, handed out by name and type so tensor bytes land where they stay: F16 into the
    /// embedding, F32 into float arrays, I2_S into their packed byte arrays. The file layout was validated before any
    /// tensor is read, so each expected name appears once with its expected type.
    /// </summary>
    private sealed class Buffers
    {
        private readonly Dictionary<string, (TensorInfo Tensor, byte[] Bytes)> _ternary = new(StringComparer.Ordinal);
        private readonly Dictionary<string, float[]> _floats = new(StringComparer.Ordinal);
        private Half[] _embedding = [];

        public Span<byte> Destination(TensorInfo tensor)
        {
            switch (tensor.Type)
            {
                case TensorType.F16:
                    _embedding = new Half[tensor.ElementCount];
                    return MemoryMarshal.AsBytes(_embedding.AsSpan());
                case TensorType.F32:
                    float[] values = new float[tensor.ElementCount];
                    _floats.Add(tensor.Name, values);
                    return MemoryMarshal.AsBytes(values.AsSpan());
                default:
                    byte[] bytes = new byte[tensor.ByteLength];
                    _ternary.Add(tensor.Name, (tensor, bytes));
                    return bytes;
            }
        }

        public BitNetWeights Build(BitNetHyperparameters p)
        {
            var blocks = new BitNetBlock[p.BlockCount];
            for (int b = 0; b < blocks.Length; b++)
            {
                string prefix = $"blk.{b}.";
                blocks[b] = new BitNetBlock(
                    _floats[prefix + "attn_norm.weight"],
                    Ternary(prefix + "attn_q.weight"),
                    Ternary(prefix + "attn_k.weight"),
                    Ternary(prefix + "attn_v.weight"),
                    _floats[prefix + "attn_sub_norm.weight"],
                    Ternary(prefix + "attn_output.weight"),
                    _floats[prefix + "ffn_norm.weight"],
                    Ternary(prefix + "ffn_gate.weight"),
                    Ternary(prefix + "ffn_up.weight"),
                    _floats[prefix + "ffn_sub_norm.weight"],
                    Ternary(prefix + "ffn_down.weight"));
            }

            return new BitNetWeights(p, _embedding, blocks, _floats["output_norm.weight"]);
        }

        private TernaryLinear Ternary(string name)
        {
            (TensorInfo tensor, byte[] bytes) = _ternary[name];
            return TernaryLinear.FromTensor(tensor, bytes);
        }
    }
}

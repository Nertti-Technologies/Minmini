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

    public static BitNetWeights Load(IModelFile model, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        BitNetHyperparameters p = model.Hyperparameters;

        TensorInfo embeddingTensor = model.GetTensor("token_embd.weight");
        var embedding = new Half[embeddingTensor.ElementCount];
        model.CopyTensor(embeddingTensor, MemoryMarshal.AsBytes(embedding.AsSpan()));

        var blocks = new BitNetBlock[p.BlockCount];
        for (int b = 0; b < blocks.Length; b++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string prefix = $"blk.{b}.";
            blocks[b] = new BitNetBlock(
                Floats(model, prefix + "attn_norm.weight"),
                TernaryLinear.Load(model, prefix + "attn_q.weight"),
                TernaryLinear.Load(model, prefix + "attn_k.weight"),
                TernaryLinear.Load(model, prefix + "attn_v.weight"),
                Floats(model, prefix + "attn_sub_norm.weight"),
                TernaryLinear.Load(model, prefix + "attn_output.weight"),
                Floats(model, prefix + "ffn_norm.weight"),
                TernaryLinear.Load(model, prefix + "ffn_gate.weight"),
                TernaryLinear.Load(model, prefix + "ffn_up.weight"),
                Floats(model, prefix + "ffn_sub_norm.weight"),
                TernaryLinear.Load(model, prefix + "ffn_down.weight"));
        }

        return new BitNetWeights(p, embedding, blocks, Floats(model, "output_norm.weight"));
    }

    // Model files are little-endian, as are all supported CPUs, so the bytes are the floats.
    private static float[] Floats(IModelFile model, string name)
    {
        TensorInfo tensor = model.GetTensor(name);
        var values = new float[tensor.ElementCount];
        model.CopyTensor(tensor, MemoryMarshal.AsBytes(values.AsSpan()));
        return values;
    }
}

namespace Minmini.Gguf;

/// <summary>
/// The exact tensor set of a BitNet b1.58 model, derived from its hyperparameters: every tensor present once, with
/// the expected shape and type, and nothing else. The output projection is tied to the token embedding, so the file
/// has no separate output tensor.
/// </summary>
internal static class BitNetTensorLayout
{
    public static void Validate(BitNetHyperparameters p, IReadOnlyList<TensorInfo> tensors)
    {
        ArgumentNullException.ThrowIfNull(p);
        ArgumentNullException.ThrowIfNull(tensors);

        Dictionary<string, (TensorType Type, long[] Shape)> expected = Expected(p);
        foreach (TensorInfo tensor in tensors)
        {
            if (!expected.Remove(tensor.Name, out (TensorType Type, long[] Shape) want))
            {
                throw new ModelFileException(
                    ModelFileErrorCodes.TensorShape,
                    $"tensor '{tensor.Name}' is not part of a BitNet b1.58 model. Use the published BitNet b1.58 GGUF file.");
            }

            if (tensor.Type != want.Type)
            {
                throw new ModelFileException(
                    ModelFileErrorCodes.UnexpectedTensorType,
                    $"tensor '{tensor.Name}' declares type {Name(tensor.Type)}, expected {Name(want.Type)}.");
            }

            if (!tensor.Shape.SequenceEqual(want.Shape))
            {
                throw new ModelFileException(
                    ModelFileErrorCodes.TensorShape,
                    $"tensor '{tensor.Name}' has shape [{string.Join(", ", tensor.Shape)}], expected [{string.Join(", ", want.Shape)}] from the file's metadata. The file is corrupt.");
            }
        }

        if (expected.Count > 0)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.TensorShape,
                $"tensor '{expected.Keys.Order(StringComparer.Ordinal).First()}' is missing ({expected.Count} missing in all). The file is incomplete; download it again.");
        }
    }

    private static Dictionary<string, (TensorType, long[])> Expected(BitNetHyperparameters p)
    {
        long e = p.EmbeddingLength;
        long ff = p.FeedForwardLength;
        long kv = (long)p.EmbeddingLength / p.HeadCount * p.KeyValueHeadCount;
        var tensors = new Dictionary<string, (TensorType, long[])>(StringComparer.Ordinal)
        {
            ["token_embd.weight"] = (TensorType.F16, [e, p.VocabularySize]),
            ["output_norm.weight"] = (TensorType.F32, [e]),
        };

        for (int b = 0; b < p.BlockCount; b++)
        {
            string block = $"blk.{b}.";
            tensors[block + "attn_norm.weight"] = (TensorType.F32, [e]);
            tensors[block + "attn_sub_norm.weight"] = (TensorType.F32, [e]);
            tensors[block + "ffn_norm.weight"] = (TensorType.F32, [e]);
            tensors[block + "ffn_sub_norm.weight"] = (TensorType.F32, [ff]);
            // Query, key and value share their input length e, and gate and up share e: the forward pass quantizes each
            // shared input once for the products that read it (P1-R3f, ForwardPass.Linear), and checks it at run time.
            tensors[block + "attn_q.weight"] = (TensorType.I2S, [e, e]);
            tensors[block + "attn_k.weight"] = (TensorType.I2S, [e, kv]);
            tensors[block + "attn_v.weight"] = (TensorType.I2S, [e, kv]);
            tensors[block + "attn_output.weight"] = (TensorType.I2S, [e, e]);
            tensors[block + "ffn_gate.weight"] = (TensorType.I2S, [e, ff]);
            tensors[block + "ffn_up.weight"] = (TensorType.I2S, [e, ff]);
            tensors[block + "ffn_down.weight"] = (TensorType.I2S, [ff, e]);
        }

        return tensors;
    }

    private static string Name(TensorType type) => type == TensorType.I2S ? "I2_S" : type.ToString();
}

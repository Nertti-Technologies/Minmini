namespace Minmini.Gguf;

/// <summary>
/// The model dimensions of a BitNet b1.58 file, read from its metadata and checked for consistency, so later code
/// can size buffers and shapes from them without re-checking.
/// </summary>
/// <param name="VocabularySize">Number of tokens.</param>
/// <param name="ContextLength">Longest sequence the model was trained for, in tokens.</param>
/// <param name="EmbeddingLength">Width of the hidden state.</param>
/// <param name="BlockCount">Number of transformer blocks.</param>
/// <param name="FeedForwardLength">Width of the feed-forward layer.</param>
/// <param name="HeadCount">Attention query heads.</param>
/// <param name="KeyValueHeadCount">Attention key and value heads (grouped-query attention).</param>
/// <param name="RopeDimensionCount">Dimensions of each head that rotary positions apply to.</param>
/// <param name="RopeFrequencyBase">Base of the rotary position frequencies.</param>
/// <param name="RmsNormEpsilon">Epsilon of the RMS normalisation.</param>
/// <remarks>
/// Only instances from <see cref="IModelFile.Hyperparameters"/> have been checked. The constructor checks nothing,
/// so no Minmini API takes hyperparameters as input; they are a description of a loaded file.
/// </remarks>
internal sealed record BitNetHyperparameters(
    int VocabularySize,
    int ContextLength,
    int EmbeddingLength,
    int BlockCount,
    int FeedForwardLength,
    int HeadCount,
    int KeyValueHeadCount,
    int RopeDimensionCount,
    float RopeFrequencyBase,
    float RmsNormEpsilon)
{
    /// <summary>The <c>general.architecture</c> value of a supported file.</summary>
    public const string Architecture = "bitnet-b1.58";

    private const string ArchitectureKey = "general.architecture";
    private const string Prefix = Architecture + ".";

    // Caps are estimates: each is at least 8 times the official 2B model's value (vocabulary 128,256, context
    // 4,096, embedding 2,560, 30 blocks, feed-forward 6,912, 20 heads). They keep every size computed from these
    // numbers within int and array limits; they do not bound memory on their own. Weight memory is bounded by the
    // file's length, because every weight tensor must be in the file; the key/value cache grows with the tokens
    // actually processed (ForwardPass). A real model above a cap needs a deliberate change here.
    private const uint MaxVocabularySize = 1 << 20;
    private const uint MaxContextLength = 1 << 20;
    private const uint MaxEmbeddingLength = 1 << 16;
    private const uint MaxBlockCount = 1 << 10;
    private const uint MaxFeedForwardLength = 1 << 18;
    private const uint MaxHeadCount = 1 << 10;

    /// <summary>Reads and validates the hyperparameters; throws MN1008 for another architecture, MN1007 otherwise.</summary>
    internal static BitNetHyperparameters FromMetadata(GgufMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);

        string architecture = metadata.GetString(ArchitectureKey);
        if (!string.Equals(architecture, Architecture, StringComparison.Ordinal))
        {
            // The value is not quoted: it is file content of any length.
            throw new ModelFileException(
                ModelFileErrorCodes.UnsupportedArchitecture,
                $"the file's '{ArchitectureKey}' is not '{Architecture}', the only supported architecture. Use a BitNet b1.58 GGUF file.");
        }

        int vocabulary = Count(metadata, "vocab_size", MaxVocabularySize);
        int context = Count(metadata, "context_length", MaxContextLength);
        int embedding = Count(metadata, "embedding_length", MaxEmbeddingLength);
        int blocks = Count(metadata, "block_count", MaxBlockCount);
        int feedForward = Count(metadata, "feed_forward_length", MaxFeedForwardLength);
        int heads = Count(metadata, "attention.head_count", MaxHeadCount);
        int kvHeads = Count(metadata, "attention.head_count_kv", MaxHeadCount);
        int ropeDimensions = Count(metadata, "rope.dimension_count", MaxEmbeddingLength);
        float ropeBase = metadata.GetFloat32(Prefix + "rope.freq_base");
        float epsilon = metadata.GetFloat32(Prefix + "attention.layer_norm_rms_epsilon");

        Require(embedding % heads == 0, "attention.head_count", $"must divide embedding_length ({embedding})");
        Require(kvHeads <= heads && heads % kvHeads == 0, "attention.head_count_kv", $"must divide attention.head_count ({heads})");
        int headDimension = embedding / heads;

        // One block's keys for the whole context are one array of half-precision values.
        Require((long)context * headDimension * kvHeads <= Array.MaxLength, "context_length", $"times the key/value width ({headDimension * kvHeads}) must be at most {Array.MaxLength}");
        Require(ropeDimensions <= headDimension && ropeDimensions % 2 == 0, "rope.dimension_count", $"must be even and at most the head dimension ({headDimension})");
        Require(float.IsFinite(ropeBase) && ropeBase > 1f, "rope.freq_base", "must be a finite number above 1");
        Require(float.IsFinite(epsilon) && epsilon > 0f && epsilon < 1f, "attention.layer_norm_rms_epsilon", "must be between 0 and 1");

        return new BitNetHyperparameters(vocabulary, context, embedding, blocks, feedForward, heads, kvHeads, ropeDimensions, ropeBase, epsilon);
    }

    private static int Count(GgufMetadata metadata, string name, uint max)
    {
        uint value = metadata.GetUInt32(Prefix + name);
        Require(value >= 1 && value <= max, name, $"must be from 1 to {max}, but is {value}");
        return (int)value;
    }

    private static void Require(bool condition, string name, string rule)
    {
        if (!condition)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Metadata,
                $"metadata key '{Prefix}{name}' {rule}. The file is corrupt or not a supported model.");
        }
    }
}

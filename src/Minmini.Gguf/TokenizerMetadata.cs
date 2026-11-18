namespace Minmini.Gguf;

/// <summary>Kinds of vocabulary entry, as the file's <c>tokenizer.ggml.token_type</c> array stores them.</summary>
internal enum TokenType
{
    /// <summary>Not defined.</summary>
    Undefined = 0,

    /// <summary>An ordinary token, produced by encoding text.</summary>
    Normal = 1,

    /// <summary>Unknown-token marker.</summary>
    Unknown = 2,

    /// <summary>A control token such as begin-of-text; never produced by encoding user text.</summary>
    Control = 3,

    /// <summary>A token added by the model's authors.</summary>
    UserDefined = 4,

    /// <summary>Unused slot.</summary>
    Unused = 5,

    /// <summary>A raw byte.</summary>
    Byte = 6,
}

/// <summary>
/// The tokenizer section of a model file's metadata, checked for presence, types and consistent counts. Whether the
/// vocabulary is usable (byte tokens present, merges resolvable) is checked by the tokenizer that builds from it.
/// </summary>
/// <param name="Model">Tokenizer family (<c>tokenizer.ggml.model</c>), for example <c>gpt2</c> for byte-level BPE.</param>
/// <param name="PreTokenizer">Text-splitting rule name (<c>tokenizer.ggml.pre</c>), or null when the file omits it.</param>
/// <param name="Tokens">Token text by ID.</param>
/// <param name="TokenTypes">Token kind by ID.</param>
/// <param name="Merges">Byte-pair merges in priority order, each two token texts separated by one space.</param>
/// <param name="BeginOfSequenceId">ID of the begin-of-sequence token.</param>
/// <param name="EndOfSequenceId">ID of the end-of-sequence token.</param>
/// <param name="AddBeginOfSequence">Whether prompts start with the begin-of-sequence token, or null when unstated.</param>
/// <param name="ChatTemplate">The chat template text, or null when the file has none.</param>
/// <remarks>
/// The constructor checks nothing. A tokenizer built from an instance checks everything it relies on, so a
/// hand-built instance is refused with an MN2xxx code rather than trusted.
/// </remarks>
internal sealed record TokenizerMetadata(
    string Model,
    string? PreTokenizer,
    IReadOnlyList<string> Tokens,
    IReadOnlyList<TokenType> TokenTypes,
    IReadOnlyList<string> Merges,
    int BeginOfSequenceId,
    int EndOfSequenceId,
    bool? AddBeginOfSequence,
    string? ChatTemplate)
{
    private const string Prefix = "tokenizer.";

    /// <summary>Reads the tokenizer keys; throws MN1007 if one is missing, mistyped or inconsistent.</summary>
    internal static TokenizerMetadata FromMetadata(GgufMetadata metadata, int vocabularySize)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        string[] tokens = metadata.GetArray<string>(Prefix + "ggml.tokens", GgufValueType.String);
        int[] types = metadata.GetArray<int>(Prefix + "ggml.token_type", GgufValueType.Int32);
        string[] merges = metadata.GetArray<string>(Prefix + "ggml.merges", GgufValueType.String);

        Require(tokens.Length == vocabularySize, "ggml.tokens", $"must have one entry per token ({vocabularySize}), but has {tokens.Length}");
        Require(types.Length == tokens.Length, "ggml.token_type", $"must have one entry per token ({tokens.Length}), but has {types.Length}");
        var tokenTypes = new TokenType[types.Length];
        for (int i = 0; i < types.Length; i++)
        {
            Require(types[i] is >= 0 and <= (int)TokenType.Byte, "ggml.token_type", $"entry {i} must be from 0 to {(int)TokenType.Byte}, but is {types[i]}");
            tokenTypes[i] = (TokenType)types[i];
        }

        int bos = Id(metadata, "ggml.bos_token_id", vocabularySize);
        int eos = Id(metadata, "ggml.eos_token_id", vocabularySize);
        return new TokenizerMetadata(
            metadata.GetString(Prefix + "ggml.model"),
            metadata.GetStringOrNull(Prefix + "ggml.pre"),
            Array.AsReadOnly(tokens),
            Array.AsReadOnly(tokenTypes),
            Array.AsReadOnly(merges),
            bos,
            eos,
            metadata.GetBoolOrNull(Prefix + "ggml.add_bos_token"),
            metadata.GetStringOrNull(Prefix + "chat_template"));
    }

    private static int Id(GgufMetadata metadata, string name, int vocabularySize)
    {
        uint id = metadata.GetUInt32(Prefix + name);
        Require(id < vocabularySize, name, $"must be a token ID below {vocabularySize}, but is {id}");
        return (int)id;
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

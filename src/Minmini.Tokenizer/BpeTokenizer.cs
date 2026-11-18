using System.Text;
using Minmini.Gguf;

namespace Minmini.Tokenizer;

/// <summary>
/// Byte-level byte-pair encoding, built from a model file's vocabulary and merges. Text is split by the
/// pre-tokenizer; each piece becomes UTF-8 bytes shown in the byte-level alphabet. A piece that is itself a vocabulary
/// entry becomes that token; otherwise its bytes are merged pair by pair, lowest merge rank first and leftmost first
/// among equal ranks, as the official tokenizer does. Immutable after construction, so safe to share across threads.
/// </summary>
internal sealed class BpeTokenizer : ModelTokenizer
{
    /// <summary>Pre-tokenizer names a file may carry in <c>tokenizer.ggml.pre</c>, and what they mean.</summary>
    private static readonly Dictionary<string, PreTokenizer> s_preTokenizerNames = new(StringComparer.Ordinal)
    {
        ["llama-bpe"] = PreTokenizer.Llama3,
    };

    private readonly string[] _tokens;
    private readonly bool[] _special;
    private readonly bool[] _control;
    private readonly Dictionary<string, int> _ordinary;
    private readonly int[] _byteTokens;
    private readonly Dictionary<long, (int Rank, int Merged)> _merges;

    private BpeTokenizer(TokenizerMetadata metadata, string[] tokens, bool[] special, Dictionary<string, int> ordinary, int[] byteTokens, Dictionary<long, (int Rank, int Merged)> merges)
    {
        _tokens = tokens;
        _special = special;
        _control = [.. metadata.TokenTypes.Select(t => t == TokenType.Control)];
        _ordinary = ordinary;

        // Byte-level token text has one character per byte, so this is the most bytes one token can cover.
        LongestTokenBytes = ordinary.Keys.Max(t => t.Length);
        _byteTokens = byteTokens;
        _merges = merges;
        BeginOfSequenceId = metadata.BeginOfSequenceId;
        EndOfSequenceId = metadata.EndOfSequenceId;
    }

    /// <inheritdoc />
    public override int VocabularySize => _tokens.Length;

    /// <inheritdoc />
    public override int BeginOfSequenceId { get; }

    /// <inheritdoc />
    public override int EndOfSequenceId { get; }

    /// <summary>The most bytes of text one ordinary token covers: text of n bytes needs at least n / this tokens.</summary>
    internal int LongestTokenBytes { get; }

    /// <summary>Whether the token is a control token (never produced from text).</summary>
    internal bool IsControl(int id) => (uint)id < (uint)_control.Length && _control[id];

    /// <summary>Builds the tokenizer of an open model file.</summary>
    /// <param name="model">The model file.</param>
    /// <param name="manifestPreTokenizer">The pre-tokenizer named by the model's manifest entry, which is pinned by
    /// the file's SHA-256; null when the file is not in the manifest.</param>
    public static BpeTokenizer FromModel(IModelFile model, PreTokenizer? manifestPreTokenizer)
    {
        ArgumentNullException.ThrowIfNull(model);
        return Create(model.Tokenizer, manifestPreTokenizer);
    }

    /// <summary>
    /// Builds a tokenizer from tokenizer metadata. The pre-tokenizer comes from the file's key when present and known,
    /// else from the manifest (ADR-004, decision 18); an unknown key, a key that disagrees with the manifest, or
    /// neither source is MN2002. An unusable vocabulary is MN2003.
    /// </summary>
    public static BpeTokenizer Create(TokenizerMetadata metadata, PreTokenizer? manifestPreTokenizer)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        if (!string.Equals(metadata.Model, "gpt2", StringComparison.Ordinal))
        {
            // The value is not quoted: it is file content.
            throw new TokenizerException(
                TokenizerErrorCodes.UnsupportedModel,
                "the file's tokenizer ('tokenizer.ggml.model') is not byte-level BPE ('gpt2'), the only supported kind. Use the published BitNet b1.58 GGUF file.");
        }

        _ = ResolvePreTokenizer(metadata.PreTokenizer, manifestPreTokenizer);
        CheckShape(metadata);

        string[] tokens = [.. metadata.Tokens];
        bool[] special = new bool[tokens.Length];
        var ordinary = new Dictionary<string, int>(tokens.Length, StringComparer.Ordinal);
        for (int id = 0; id < tokens.Length; id++)
        {
            // Control and user-defined tokens are written as literal text, never reached by encoding user text.
            special[id] = metadata.TokenTypes[id] is TokenType.Control or TokenType.UserDefined;
            if (special[id])
            {
                continue;
            }

            foreach (char c in tokens[id])
            {
                if (!ByteLevel.TryToByte(c, out _))
                {
                    throw Vocabulary($"token {id} holds a character outside the byte-level alphabet");
                }
            }

            if (tokens[id].Length == 0 || !ordinary.TryAdd(tokens[id], id))
            {
                throw Vocabulary($"token {id} is empty or repeats an earlier token");
            }
        }

        int[] byteTokens = new int[256];
        for (int b = 0; b < 256; b++)
        {
            if (!ordinary.TryGetValue(ByteLevel.ToChar((byte)b).ToString(), out byteTokens[b]))
            {
                throw Vocabulary($"there is no token for byte {b}");
            }
        }

        var merges = new Dictionary<long, (int Rank, int Merged)>(metadata.Merges.Count);
        for (int rank = 0; rank < metadata.Merges.Count; rank++)
        {
            string merge = metadata.Merges[rank];
            int space = merge.IndexOf(' ', StringComparison.Ordinal);
            if (space <= 0 || space == merge.Length - 1 || merge.IndexOf(' ', space + 1) >= 0)
            {
                throw Vocabulary($"merge {rank} is not two tokens separated by one space");
            }

            if (!ordinary.TryGetValue(merge[..space], out int left)
                || !ordinary.TryGetValue(merge[(space + 1)..], out int right)
                || !ordinary.TryGetValue(string.Concat(merge.AsSpan(0, space), merge.AsSpan(space + 1)), out int merged))
            {
                throw Vocabulary($"merge {rank} names a token, or makes one, that is not in the vocabulary");
            }

            // A repeated pair keeps its first, highest-priority rank.
            merges.TryAdd(Key(left, right), (rank, merged));
        }

        return new BpeTokenizer(metadata, tokens, special, ordinary, byteTokens, merges);
    }

    // A file's metadata is checked by the reader (MN1007); a hand-built instance is checked here, so nothing below
    // trusts counts, nulls or IDs it did not see checked (P1-R3a, P2 code m4).
    private static void CheckShape(TokenizerMetadata metadata)
    {
        if (metadata.Tokens is null || metadata.TokenTypes is null || metadata.Merges is null)
        {
            throw Vocabulary("the token, type or merge list is missing");
        }

        if (metadata.Tokens.Count == 0 || metadata.TokenTypes.Count != metadata.Tokens.Count)
        {
            throw Vocabulary($"there are {metadata.Tokens.Count} tokens and {metadata.TokenTypes.Count} token types; they must be equal and non-zero");
        }

        for (int id = 0; id < metadata.Tokens.Count; id++)
        {
            if (metadata.Tokens[id] is null || !Enum.IsDefined(metadata.TokenTypes[id]))
            {
                throw Vocabulary($"token {id} is missing or has an unknown type");
            }

            if (metadata.TokenTypes[id] is TokenType.Control or TokenType.UserDefined && metadata.Tokens[id].Length == 0)
            {
                throw Vocabulary($"control token {id} has no text");
            }
        }

        for (int rank = 0; rank < metadata.Merges.Count; rank++)
        {
            if (metadata.Merges[rank] is null)
            {
                throw Vocabulary($"merge {rank} is missing");
            }
        }

        if ((uint)metadata.BeginOfSequenceId >= (uint)metadata.Tokens.Count || (uint)metadata.EndOfSequenceId >= (uint)metadata.Tokens.Count)
        {
            throw Vocabulary($"the begin- or end-of-sequence ID is outside the {metadata.Tokens.Count}-token vocabulary");
        }
    }

    /// <summary>Returns the ID of the control or user-defined token with exactly this text, or null.</summary>
    internal int? FindControlToken(string text)
    {
        for (int id = 0; id < _tokens.Length; id++)
        {
            if (_special[id] && string.Equals(_tokens[id], text, StringComparison.Ordinal))
            {
                return id;
            }
        }

        return null;
    }

    /// <inheritdoc />
    public override IReadOnlyList<int> Encode(string text)
    {
        var output = new List<int>(text?.Length / 3 ?? 0);
        _ = TryEncode(text!, output, int.MaxValue, CancellationToken.None);
        return output;
    }

    /// <summary>
    /// Appends the tokens of <paramref name="text"/> to <paramref name="output"/>, unless that would make it longer
    /// than <paramref name="maxTokens"/>: then returns false as soon as that is certain, before most of the work, and
    /// leaves <paramref name="output"/> partly filled. Text far too long is refused without being split.
    /// </summary>
    internal bool TryEncode(string text, List<int> output, int maxTokens, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(text);

        // Every UTF-16 unit is at least one UTF-8 byte, and one token covers at most LongestTokenBytes bytes.
        if (text.Length > (long)(maxTokens - output.Count) * LongestTokenBytes)
        {
            return false;
        }

        var pieces = new List<(int Start, int Length)>();
        Llama3Splitter.Split(text, pieces);

        var mapped = new StringBuilder();
        byte[] buffer = [];
        foreach ((int start, int length) in pieces)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int byteCount = Encoding.UTF8.GetMaxByteCount(length);
            if (buffer.Length < byteCount)
            {
                buffer = new byte[byteCount];
            }

            int written = Encoding.UTF8.GetBytes(text.AsSpan(start, length), buffer);
            if (output.Count + ((long)written + LongestTokenBytes - 1) / LongestTokenBytes > maxTokens)
            {
                return false;
            }

            ReadOnlySpan<byte> bytes = buffer.AsSpan(0, written);
            mapped.Clear();
            foreach (byte b in bytes)
            {
                mapped.Append(ByteLevel.ToChar(b));
            }

            if (_ordinary.TryGetValue(mapped.ToString(), out int whole))
            {
                output.Add(whole);
            }
            else
            {
                MergePiece(bytes, output);
            }

            if (output.Count > maxTokens)
            {
                return false;
            }
        }

        return true;
    }

    /// <inheritdoc />
    public override string Decode(ReadOnlySpan<int> tokens)
    {
        var bytes = new List<byte>(tokens.Length * 4);
        foreach (int id in tokens)
        {
            AppendBytes(id, bytes);
        }

        return Encoding.UTF8.GetString([.. bytes]);
    }

    /// <inheritdoc />
    public override TokenStreamDecoder CreateStreamDecoder() => new(this);

    /// <summary>Appends the bytes a token stands for: its text for control tokens, else its byte-level bytes.</summary>
    internal void AppendBytes(int id, List<byte> bytes)
    {
        if ((uint)id >= (uint)_tokens.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(id), id, $"Token IDs run from 0 to {_tokens.Length - 1}.");
        }

        if (_special[id])
        {
            bytes.AddRange(Encoding.UTF8.GetBytes(_tokens[id]));
            return;
        }

        foreach (char c in _tokens[id])
        {
            // Every character was checked against the alphabet when the tokenizer was built.
            ByteLevel.TryToByte(c, out byte b);
            bytes.Add(b);
        }
    }

    private static PreTokenizer ResolvePreTokenizer(string? fileName, PreTokenizer? manifest)
    {
        if (fileName is null)
        {
            return manifest ?? throw new TokenizerException(
                TokenizerErrorCodes.PreTokenizer,
                "the file does not name its pre-tokenizer ('tokenizer.ggml.pre') and is not a known model, so its text-splitting rule is unknown. Use the published BitNet b1.58 GGUF file.");
        }

        if (!s_preTokenizerNames.TryGetValue(fileName, out PreTokenizer named))
        {
            throw new TokenizerException(
                TokenizerErrorCodes.PreTokenizer,
                "the file's pre-tokenizer ('tokenizer.ggml.pre') is not one Minmini supports. Use the published BitNet b1.58 GGUF file.");
        }

        if (manifest is { } expected && expected != named)
        {
            throw new TokenizerException(
                TokenizerErrorCodes.PreTokenizer,
                $"the file's pre-tokenizer ('tokenizer.ggml.pre') is {named}, but the model's manifest entry says {expected}. The file is not the published model.");
        }

        return named;
    }

    // Merges the bytes of one piece with a priority queue over adjacent pairs, so a long piece costs n log n rather
    // than n squared. Symbols form a linked list; a queued pair is stale once either side has been merged away.
    private void MergePiece(ReadOnlySpan<byte> bytes, List<int> output)
    {
        int n = bytes.Length;
        int[] ids = new int[n];
        int[] next = new int[n];
        int[] previous = new int[n];
        for (int i = 0; i < n; i++)
        {
            ids[i] = _byteTokens[bytes[i]];
            next[i] = i + 1 < n ? i + 1 : -1;
            previous[i] = i - 1;
        }

        var queue = new PriorityQueue<(int Left, int Right, int LeftId, int RightId), (int Rank, int Position)>();
        for (int i = 0; i + 1 < n; i++)
        {
            Enqueue(queue, ids, i, i + 1);
        }

        while (queue.TryDequeue(out (int Left, int Right, int LeftId, int RightId) pair, out _))
        {
            if (next[pair.Left] != pair.Right || ids[pair.Left] != pair.LeftId || ids[pair.Right] != pair.RightId)
            {
                continue;
            }

            ids[pair.Left] = _merges[Key(pair.LeftId, pair.RightId)].Merged;
            ids[pair.Right] = -1;
            next[pair.Left] = next[pair.Right];
            if (next[pair.Left] >= 0)
            {
                previous[next[pair.Left]] = pair.Left;
                Enqueue(queue, ids, pair.Left, next[pair.Left]);
            }

            if (previous[pair.Left] >= 0)
            {
                Enqueue(queue, ids, previous[pair.Left], pair.Left);
            }
        }

        for (int i = 0; i >= 0; i = next[i])
        {
            output.Add(ids[i]);
        }
    }

    private void Enqueue(PriorityQueue<(int, int, int, int), (int Rank, int Position)> queue, int[] ids, int left, int right)
    {
        if (_merges.TryGetValue(Key(ids[left], ids[right]), out (int Rank, int Merged) merge))
        {
            queue.Enqueue((left, right, ids[left], ids[right]), (merge.Rank, left));
        }
    }

    private static long Key(int left, int right) => ((long)left << 32) | (uint)right;

    private static TokenizerException Vocabulary(string detail) =>
        new(TokenizerErrorCodes.Vocabulary, $"the file's tokenizer cannot be built: {detail}. The file is corrupt or not a supported model.");
}

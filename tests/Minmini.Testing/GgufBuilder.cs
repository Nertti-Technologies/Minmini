using System.Text;

namespace Minmini.Testing;

/// <summary>
/// Writes synthetic GGUF files for tests, valid or deliberately broken. Every field can be overridden, and raw
/// entries let a test write bytes no valid writer would produce.
/// </summary>
public sealed class GgufBuilder
{
    /// <summary>"GGUF" as a little-endian uint32.</summary>
    public const uint GgufMagic = 0x46554747;

    // Value type codes as stored on disk.
    public const uint TypeUInt8 = 0;
    public const uint TypeInt8 = 1;
    public const uint TypeUInt16 = 2;
    public const uint TypeInt16 = 3;
    public const uint TypeUInt32 = 4;
    public const uint TypeInt32 = 5;
    public const uint TypeFloat32 = 6;
    public const uint TypeBool = 7;
    public const uint TypeString = 8;
    public const uint TypeArray = 9;
    public const uint TypeUInt64 = 10;
    public const uint TypeInt64 = 11;
    public const uint TypeFloat64 = 12;

    public const uint TensorF32 = 0;
    public const uint TensorF16 = 1;
    public const uint TensorI2S = 36;

    private readonly List<Action<BinaryWriter>> _entries = [];
    private readonly List<Tensor> _tensors = [];

    public uint Magic { get; set; } = GgufMagic;

    public uint Version { get; set; } = 3;

    /// <summary>Written as the tensor count. Defaults to the number of added tensors.</summary>
    public ulong? TensorCountOverride { get; set; }

    /// <summary>Alignment of tensor data. Matches the format default unless a test changes it.</summary>
    public uint Alignment { get; set; } = 32;

    /// <summary>Bytes appended after the last tensor.</summary>
    public int TrailingBytes { get; set; }

    /// <summary>Kept for header-only tests: same as <see cref="TensorCountOverride"/>.</summary>
    public ulong TensorCount
    {
        get => TensorCountOverride ?? (ulong)_tensors.Count;
        set => TensorCountOverride = value;
    }

    /// <summary>When set, written instead of the real number of metadata entries.</summary>
    public ulong? MetadataCountOverride { get; set; }

    /// <summary>
    /// Metadata of the official BitNet b1.58 2B file (measured 18 Nov 2026), without the tokenizer arrays.
    /// </summary>
    public static GgufBuilder BitNet() => new GgufBuilder()
        .AddString("general.architecture", "bitnet-b1.58")
        .AddString("general.name", "bitnet2b")
        .AddUInt32("general.file_type", 40)
        .AddUInt32("general.quantization_version", 2)
        .AddUInt32("bitnet-b1.58.vocab_size", 128_256)
        .AddUInt32("bitnet-b1.58.context_length", 4_096)
        .AddUInt32("bitnet-b1.58.embedding_length", 2_560)
        .AddUInt32("bitnet-b1.58.block_count", 30)
        .AddUInt32("bitnet-b1.58.feed_forward_length", 6_912)
        .AddUInt32("bitnet-b1.58.rope.dimension_count", 128)
        .AddFloat32("bitnet-b1.58.rope.freq_base", 500_000f)
        .AddUInt32("bitnet-b1.58.attention.head_count", 20)
        .AddUInt32("bitnet-b1.58.attention.head_count_kv", 5)
        .AddFloat32("bitnet-b1.58.attention.layer_norm_rms_epsilon", 1e-5f);

    public GgufBuilder AddUInt32(string key, uint value) => Add(key, TypeUInt32, w => w.Write(value));

    public GgufBuilder AddUInt64(string key, ulong value) => Add(key, TypeUInt64, w => w.Write(value));

    public GgufBuilder AddFloat32(string key, float value) => Add(key, TypeFloat32, w => w.Write(value));

    public GgufBuilder AddString(string key, string value) => Add(key, TypeString, w => WriteString(w, value));

    /// <summary>Writes a bool as the raw byte given, so invalid values can be tested.</summary>
    public GgufBuilder AddBoolByte(string key, byte value) => Add(key, TypeBool, w => w.Write(value));

    public GgufBuilder AddStringArray(string key, params string[] values) => Add(key, TypeArray, w =>
    {
        w.Write(TypeString);
        w.Write((ulong)values.Length);
        foreach (string value in values)
        {
            WriteString(w, value);
        }
    });

    public GgufBuilder AddUInt32Array(string key, params uint[] values) => Add(key, TypeArray, w =>
    {
        w.Write(TypeUInt32);
        w.Write((ulong)values.Length);
        foreach (uint value in values)
        {
            w.Write(value);
        }
    });

    /// <summary>Adds an entry with the given key and type code, followed by raw value bytes.</summary>
    /// <summary>
    /// Adds the tokenizer keys a model file needs: model, tokens, token types (all normal unless given), merges and
    /// the begin- and end-of-sequence IDs; optionally the pre-tokenizer name.
    /// </summary>
    public GgufBuilder AddTokenizer(string[] tokens, string[] merges, uint bos, uint eos, int[]? types = null, string? pre = null, string model = "gpt2")
    {
        int[] tokenTypes = types ?? [.. tokens.Select(_ => 1)];
        AddString("tokenizer.ggml.model", model);
        if (pre is not null)
        {
            AddString("tokenizer.ggml.pre", pre);
        }

        AddStringArray("tokenizer.ggml.tokens", tokens);
        Add("tokenizer.ggml.token_type", TypeArray, w =>
        {
            w.Write(TypeInt32);
            w.Write((ulong)tokenTypes.Length);
            foreach (int t in tokenTypes)
            {
                w.Write(t);
            }
        });
        AddStringArray("tokenizer.ggml.merges", merges);
        AddUInt32("tokenizer.ggml.bos_token_id", bos);
        return AddUInt32("tokenizer.ggml.eos_token_id", eos);
    }

    public GgufBuilder Add(string key, uint type, Action<BinaryWriter> writeValue) => AddRaw(w =>
    {
        WriteString(w, key);
        w.Write(type);
        writeValue(w);
    });

    /// <summary>Adds an entry written entirely by the caller; it counts as one metadata entry.</summary>
    public GgufBuilder AddRaw(Action<BinaryWriter> writeEntry)
    {
        _entries.Add(writeEntry);
        return this;
    }

    /// <summary>Removes every entry with this key (for tests of missing metadata).</summary>
    public GgufBuilder Without(string key)
    {
        int count = _entries.Count;
        _entries.RemoveAll(entry => KeyOf(entry) == key);
        if (_entries.Count == count)
        {
            throw new ArgumentException($"No entry with key {key}.", nameof(key));
        }

        return this;
    }

    /// <summary>Adds a tensor; its offset is assigned in order with alignment padding unless overridden.</summary>
    public GgufBuilder AddTensor(string name, uint type, ulong[] shape, byte[] data, ulong? offsetOverride = null)
    {
        _tensors.Add(new Tensor(name, type, shape, data, offsetOverride));
        return this;
    }

    /// <summary>Changes one property of an added tensor (for tests of malformed directories).</summary>
    public GgufBuilder WithTensor(string name, Func<Tensor, Tensor> change)
    {
        int index = _tensors.FindIndex(t => t.Name == name);
        if (index < 0)
        {
            throw new ArgumentException($"No tensor named {name}.", nameof(name));
        }

        _tensors[index] = change(_tensors[index]);
        return this;
    }

    /// <summary>Removes a tensor.</summary>
    public GgufBuilder WithoutTensor(string name)
    {
        if (_tensors.RemoveAll(t => t.Name == name) == 0)
        {
            throw new ArgumentException($"No tensor named {name}.", nameof(name));
        }

        return this;
    }

    public byte[] Build()
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(Magic);
            writer.Write(Version);
            writer.Write(TensorCount);
            writer.Write(MetadataCountOverride ?? (ulong)_entries.Count);
            foreach (Action<BinaryWriter> entry in _entries)
            {
                entry(writer);
            }

            ulong next = 0;
            var offsets = new List<ulong>();
            foreach (Tensor tensor in _tensors)
            {
                ulong offset = tensor.OffsetOverride ?? next;
                offsets.Add(offset);
                next = AlignUp(offset + (ulong)tensor.Data.Length, Alignment);
                WriteString(writer, tensor.Name);
                writer.Write((uint)tensor.Shape.Length);
                foreach (ulong dimension in tensor.Shape)
                {
                    writer.Write(dimension);
                }

                writer.Write(tensor.Type);
                writer.Write(offset);
            }

            writer.Flush();
            long dataStart = (long)AlignUp((ulong)stream.Length, Alignment);
            for (int i = 0; i < _tensors.Count; i++)
            {
                // Offsets far outside any real file test the bounds checks; their data is not written.
                if (offsets[i] > int.MaxValue)
                {
                    continue;
                }

                long position = dataStart + (long)offsets[i];
                if (stream.Length < position)
                {
                    stream.SetLength(position);
                }

                stream.Position = position;
                stream.Write(_tensors[i].Data);
            }

            stream.Position = stream.Length;
            stream.Write(new byte[TrailingBytes]);
        }

        return stream.ToArray();
    }

    /// <summary>
    /// A complete, valid BitNet b1.58 file with small dimensions and seeded random weights: vocabulary 8, embedding
    /// 128 (one I2_S block per row), four query heads sharing two key-value heads of width 32, feed-forward 256.
    /// </summary>
    public static GgufBuilder TinyBitNet(int blocks = 2, int seed = 1, uint contextLength = 16) =>
        Tiny(blocks, seed, contextLength, [.. Enumerable.Range(0, 8).Select(i => ((char)('a' + i)).ToString())], null, bos: 0, eos: 1);

    /// <summary>
    /// The tiny model with a vocabulary a real tokenizer can use: the 256 byte-level tokens, then
    /// &lt;|begin_of_text|&gt; (256), &lt;|end_of_text|&gt; (257) and &lt;|eot_id|&gt; (258) as control tokens. Like the
    /// official file, it does not name its pre-tokenizer.
    /// </summary>
    public static GgufBuilder TinyChatModel(int seed = 1, uint contextLength = 64)
    {
        string[] tokens = [.. ByteLevelAlphabet(), "<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>"];
        int[] types = [.. Enumerable.Repeat(1, 256), 3, 3, 3];
        return Tiny(2, seed, contextLength, tokens, types, bos: 256, eos: 257);
    }

    /// <summary>The 256 byte-level token texts in byte order (printable Latin-1 bytes as themselves, the rest from U+0100).</summary>
    public static string[] ByteLevelAlphabet()
    {
        int next = 256;
        return [.. Enumerable.Range(0, 256).Select(b =>
            b is (>= '!' and <= '~') or (>= 0xA1 and <= 0xAC) or (>= 0xAE and <= 0xFF) ? ((char)b).ToString() : ((char)next++).ToString())];
    }

    private static GgufBuilder Tiny(int blocks, int seed, uint contextLength, string[] tokens, int[]? types, uint bos, uint eos)
    {
        const int Embedding = 128, Heads = 4, KvHeads = 2, FeedForward = 256;
        int vocabulary = tokens.Length;
        const int KvWidth = Embedding / Heads * KvHeads;
        var random = new Random(seed);
        GgufBuilder builder = new GgufBuilder()
            .AddString("general.architecture", "bitnet-b1.58")
            .AddUInt32("bitnet-b1.58.vocab_size", (uint)vocabulary)
            .AddUInt32("bitnet-b1.58.context_length", contextLength)
            .AddUInt32("bitnet-b1.58.embedding_length", Embedding)
            .AddUInt32("bitnet-b1.58.block_count", (uint)blocks)
            .AddUInt32("bitnet-b1.58.feed_forward_length", FeedForward)
            .AddUInt32("bitnet-b1.58.rope.dimension_count", Embedding / Heads)
            .AddFloat32("bitnet-b1.58.rope.freq_base", 10_000f)
            .AddUInt32("bitnet-b1.58.attention.head_count", Heads)
            .AddUInt32("bitnet-b1.58.attention.head_count_kv", KvHeads)
            .AddFloat32("bitnet-b1.58.attention.layer_norm_rms_epsilon", 1e-5f);
        builder.AddTokenizer(tokens, [], bos, eos, types);

        builder.AddTensor("token_embd.weight", TensorF16, [Embedding, (ulong)vocabulary], Halves(random, Embedding * vocabulary));
        for (int b = 0; b < blocks; b++)
        {
            string p = $"blk.{b}.";
            builder
                .AddTensor(p + "attn_q.weight", TensorI2S, [Embedding, Embedding], RandomI2S(random, Embedding, Embedding))
                .AddTensor(p + "attn_k.weight", TensorI2S, [Embedding, KvWidth], RandomI2S(random, Embedding, KvWidth))
                .AddTensor(p + "attn_v.weight", TensorI2S, [Embedding, KvWidth], RandomI2S(random, Embedding, KvWidth))
                .AddTensor(p + "attn_output.weight", TensorI2S, [Embedding, Embedding], RandomI2S(random, Embedding, Embedding))
                .AddTensor(p + "ffn_gate.weight", TensorI2S, [Embedding, FeedForward], RandomI2S(random, Embedding, FeedForward))
                .AddTensor(p + "ffn_up.weight", TensorI2S, [Embedding, FeedForward], RandomI2S(random, Embedding, FeedForward))
                .AddTensor(p + "ffn_down.weight", TensorI2S, [FeedForward, Embedding], RandomI2S(random, FeedForward, Embedding))
                .AddTensor(p + "attn_norm.weight", TensorF32, [Embedding], Norm(random, Embedding))
                .AddTensor(p + "attn_sub_norm.weight", TensorF32, [Embedding], Norm(random, Embedding))
                .AddTensor(p + "ffn_norm.weight", TensorF32, [Embedding], Norm(random, Embedding))
                .AddTensor(p + "ffn_sub_norm.weight", TensorF32, [FeedForward], Norm(random, FeedForward));
        }

        return builder.AddTensor("output_norm.weight", TensorF32, [Embedding], Norm(random, Embedding));
    }

    /// <summary>
    /// Packs ternary digits (-1, 0, +1), row by row, into I2_S bytes with the scale in the trailing block. Written
    /// from the format description, independently of the library, so tests compare two implementations.
    /// </summary>
    public static byte[] PackI2S(sbyte[] digits, int rowLength, float scale)
    {
        ArgumentNullException.ThrowIfNull(digits);
        byte[] bytes = new byte[(digits.Length / 4) + 32];
        for (int i = 0; i < digits.Length; i++)
        {
            int row = i / rowLength, column = i % rowLength;
            int block = column / 128, j = column % 128;
            int index = (row * rowLength / 4) + (block * 32) + (j % 32);
            bytes[index] |= (byte)((digits[i] + 1) << (6 - (2 * (j / 32))));
        }

        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(digits.Length / 4), scale);
        return bytes;
    }

    private static byte[] RandomI2S(Random random, int rowLength, int rows)
    {
        sbyte[] digits = new sbyte[rowLength * rows];
        for (int i = 0; i < digits.Length; i++)
        {
            digits[i] = (sbyte)(random.Next(3) - 1);
        }

        return PackI2S(digits, rowLength, 0.5f + random.NextSingle());
    }

    /// <summary>A tensor as the builder will write it.</summary>
    public sealed record Tensor(string Name, uint Type, ulong[] Shape, byte[] Data, ulong? OffsetOverride);

    private static ulong AlignUp(ulong value, uint alignment) => (value + alignment - 1) / alignment * alignment;

    // Embedding values uniform in [-1, 1).
    private static byte[] Halves(Random random, int count)
    {
        byte[] bytes = new byte[count * 2];
        for (int i = 0; i < count; i++)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(i * 2), (Half)((random.NextSingle() * 2) - 1));
        }

        return bytes;
    }

    // Norm weights near 1, as trained models have them.
    private static byte[] Norm(Random random, int count)
    {
        byte[] bytes = new byte[count * 4];
        for (int i = 0; i < count; i++)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4), 0.5f + random.NextSingle());
        }

        return bytes;
    }

    /// <summary>Writes a GGUF string: a uint64 byte length, then UTF-8 bytes.</summary>
    public static void WriteString(BinaryWriter writer, string value)
    {
        ArgumentNullException.ThrowIfNull(writer);
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }

    private static string? KeyOf(Action<BinaryWriter> entry)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
        {
            entry(writer);
        }

        stream.Position = 0;
        using var reader = new BinaryReader(stream);
        if (stream.Length < 8)
        {
            return null;
        }

        ulong length = reader.ReadUInt64();
        return length <= (ulong)(stream.Length - 8) ? Encoding.UTF8.GetString(reader.ReadBytes((int)length)) : null;
    }
}

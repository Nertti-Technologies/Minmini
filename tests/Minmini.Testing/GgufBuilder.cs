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

    private readonly List<Action<BinaryWriter>> _entries = [];

    public uint Magic { get; set; } = GgufMagic;

    public uint Version { get; set; } = 3;

    public ulong TensorCount { get; set; }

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
        }

        return stream.ToArray();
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

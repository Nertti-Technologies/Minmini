using System.Buffers.Binary;

namespace Minmini.Gguf;

/// <summary>The validated header of a GGUF file: everything before the tensor directory.</summary>
/// <param name="Version">Format version; always 3.</param>
/// <param name="TensorCount">Number of entries in the tensor directory, within its cap.</param>
/// <param name="Metadata">Validated metadata.</param>
/// <param name="Alignment">Tensor data alignment in bytes: <c>general.alignment</c>, or 32 when absent.</param>
/// <param name="TensorDirectoryOffset">Byte offset where the tensor directory starts.</param>
internal sealed record GgufHeader(uint Version, int TensorCount, GgufMetadata Metadata, uint Alignment, long TensorDirectoryOffset);

/// <summary>
/// Reads and validates the header and metadata of a GGUF file. Every count and length is checked against its cap
/// and against the bytes left in the file before anything is allocated.
/// </summary>
/// <remarks>
/// Caps are estimates sized from the official BitNet b1.58 2B file (measured 18 Nov 2026: 24 metadata pairs,
/// 332 tensors, longest string 282 bytes, longest array 280,147 merges) with generous headroom.
/// </remarks>
internal static class GgufHeaderReader
{
    public const uint SupportedVersion = 3;
    public const uint DefaultAlignment = 32;

    // "GGUF" read as a little-endian uint32.
    private const uint Magic = 0x46554747;

    // Magic, version, tensor count and metadata count: the smallest possible header.
    internal const int MinimumHeaderBytes = 24;

    // Estimate: the official file has 24 pairs.
    private const ulong MaxMetadataCount = 1_024;

    // Estimate: the official file has 332 tensors.
    private const ulong MaxTensorCount = 4_096;

    // The format allows 65,535; real keys are at most 45 bytes.
    private const ulong MaxKeyBytes = 256;

    // Estimate: the longest string in the official file is the 282-byte chat template.
    private const ulong MaxStringBytes = 1 << 20;

    // Estimate: the longest array in the official file is 280,147 merges; this is 3.7 times that.
    private const ulong MaxArrayElements = 1 << 20;

    // Estimate: the header and metadata of the official file end at byte 8,331,695 (measured 18 Nov 2026); this is
    // about 8 times that. Parsed metadata takes about 11 times its file size in memory (P1 code review, m9), so the
    // budget also bounds that memory to under 1 GiB.
    internal const long MaxHeaderBytes = 64L << 20;

    // Estimate: no known file aligns tensor data to more than 64 bytes.
    private const uint MaxAlignment = 1 << 16;

    private const string AlignmentKey = "general.alignment";

    /// <summary>Opens the file read-only and reads its header. I/O failures become MN1009.</summary>
    public static GgufHeader ReadFile(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1 << 16, FileOptions.SequentialScan);
            return Read(stream);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Io,
                $"the model file could not be read: {ex.Message} Check that the file exists and is readable.",
                ex);
        }
    }

    /// <summary>Reads the header from the start of a seekable stream.</summary>
    public static GgufHeader Read(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanSeek)
        {
            throw new ArgumentException("The stream must be seekable, so its length is known.", nameof(stream));
        }

        stream.Position = 0;
        var reader = new BoundedReader(stream, MaxHeaderBytes);

        if (reader.Remaining < MinimumHeaderBytes)
        {
            throw TooShort(reader.Remaining);
        }

        if (reader.ReadUInt32("magic") != Magic)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.NotGguf,
                "the file does not start with the GGUF magic bytes. It is not a GGUF model file.");
        }

        uint version = reader.ReadUInt32("version");
        if (version != SupportedVersion)
        {
            string detail = BinaryPrimitives.ReverseEndianness(version) == SupportedVersion
                ? "it is a big-endian file, and only little-endian files are supported"
                : $"version {version} is not supported, only version {SupportedVersion}";
            throw new ModelFileException(
                ModelFileErrorCodes.UnsupportedVersion,
                $"the GGUF header says {detail}. Use the published little-endian GGUF version 3 file.");
        }

        ulong tensorCount = reader.ReadUInt64("tensor count");
        CheckCap(tensorCount, MaxTensorCount, "tensor count");
        ulong metadataCount = reader.ReadUInt64("metadata count");
        CheckCap(metadataCount, MaxMetadataCount, "metadata count");

        var values = new Dictionary<string, GgufValue>((int)metadataCount, StringComparer.Ordinal);
        for (ulong i = 0; i < metadataCount; i++)
        {
            long keyStart = reader.Position;
            string key = reader.ReadString(MaxKeyBytes, $"metadata key {i}");
            if (!IsValidKey(key))
            {
                throw new ModelFileException(
                    ModelFileErrorCodes.Metadata,
                    $"metadata key {i} at byte {keyStart} is malformed: keys are dot-separated segments of a-z, 0-9, '_' and '-'. The file is corrupt.");
            }

            GgufValue value = ReadValue(reader, key);
            if (!values.TryAdd(key, value))
            {
                throw new ModelFileException(
                    ModelFileErrorCodes.Metadata,
                    $"metadata key '{key}' appears more than once. The file is corrupt or was written by a faulty converter.");
            }
        }

        var metadata = new GgufMetadata(values);
        return new GgufHeader(version, (int)tensorCount, metadata, ReadAlignment(metadata), reader.Position);
    }

    private static GgufValue ReadValue(BoundedReader reader, string key)
    {
        GgufValueType type = ReadType(reader, key);
        if (type != GgufValueType.Array)
        {
            return new GgufValue(type, null, ReadScalar(reader, type, key));
        }

        GgufValueType elementType = ReadType(reader, key);
        if (elementType == GgufValueType.Array)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Metadata,
                $"metadata key '{key}' holds nested arrays, which no supported model uses. The file is not a supported model.");
        }

        ulong count = reader.ReadUInt64($"array length of '{key}'");
        CheckCap(count, MaxArrayElements, $"array length of '{key}'");

        // Before allocating, check the file holds at least the smallest possible encoding of every element
        // (a string is at least its 8-byte length).
        reader.Require(count * MinimumBytes(elementType), $"array '{key}'");

        // Built once: a description per element would allocate a string for each of up to 1 Mi elements.
        string element = $"string in '{key}'";
        return new GgufValue(GgufValueType.Array, elementType, elementType switch
        {
            GgufValueType.UInt8 => ReadArray(count, () => reader.ReadByte(key)),
            GgufValueType.Int8 => ReadArray(count, () => (sbyte)reader.ReadByte(key)),
            GgufValueType.UInt16 => ReadArray(count, () => reader.ReadUInt16(key)),
            GgufValueType.Int16 => ReadArray(count, () => (short)reader.ReadUInt16(key)),
            GgufValueType.UInt32 => ReadArray(count, () => reader.ReadUInt32(key)),
            GgufValueType.Int32 => ReadArray(count, () => (int)reader.ReadUInt32(key)),
            GgufValueType.Float32 => ReadArray(count, () => BitConverter.UInt32BitsToSingle(reader.ReadUInt32(key))),
            GgufValueType.Bool => ReadArray(count, () => ReadBool(reader, key)),
            GgufValueType.String => ReadArray(count, () => reader.ReadString(MaxStringBytes, element)),
            GgufValueType.UInt64 => ReadArray(count, () => reader.ReadUInt64(key)),
            GgufValueType.Int64 => ReadArray(count, () => (long)reader.ReadUInt64(key)),
            GgufValueType.Float64 => (object)ReadArray(count, () => BitConverter.UInt64BitsToDouble(reader.ReadUInt64(key))),
            _ => throw new InvalidOperationException($"Unhandled element type {elementType}."),
        });
    }

    private static object ReadScalar(BoundedReader reader, GgufValueType type, string key) => type switch
    {
        GgufValueType.UInt8 => reader.ReadByte(key),
        GgufValueType.Int8 => (sbyte)reader.ReadByte(key),
        GgufValueType.UInt16 => reader.ReadUInt16(key),
        GgufValueType.Int16 => (short)reader.ReadUInt16(key),
        GgufValueType.UInt32 => reader.ReadUInt32(key),
        GgufValueType.Int32 => (int)reader.ReadUInt32(key),
        GgufValueType.Float32 => BitConverter.UInt32BitsToSingle(reader.ReadUInt32(key)),
        GgufValueType.Bool => ReadBool(reader, key),
        GgufValueType.String => reader.ReadString(MaxStringBytes, $"value of '{key}'"),
        GgufValueType.UInt64 => reader.ReadUInt64(key),
        GgufValueType.Int64 => (long)reader.ReadUInt64(key),
        GgufValueType.Float64 => BitConverter.UInt64BitsToDouble(reader.ReadUInt64(key)),
        _ => throw new InvalidOperationException($"Unhandled value type {type}."),
    };

    private static T[] ReadArray<T>(ulong count, Func<T> readElement)
    {
        var array = new T[(int)count];
        for (int i = 0; i < array.Length; i++)
        {
            array[i] = readElement();
        }

        return array;
    }

    private static GgufValueType ReadType(BoundedReader reader, string key)
    {
        long start = reader.Position;
        uint code = reader.ReadUInt32($"value type of '{key}'");
        if (code > (uint)GgufValueType.Float64)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Metadata,
                $"metadata key '{key}' has unknown value type {code} at byte {start}. The file is corrupt or uses a newer format.");
        }

        return (GgufValueType)code;
    }

    private static bool ReadBool(BoundedReader reader, string key)
    {
        long start = reader.Position;
        return reader.ReadByte(key) switch
        {
            0 => false,
            1 => true,
            byte other => throw new ModelFileException(
                ModelFileErrorCodes.Metadata,
                $"metadata key '{key}' has boolean byte {other} at byte {start}; only 0 and 1 are valid. The file is corrupt."),
        };
    }

    private static ulong MinimumBytes(GgufValueType type) => type switch
    {
        GgufValueType.UInt8 or GgufValueType.Int8 or GgufValueType.Bool => 1,
        GgufValueType.UInt16 or GgufValueType.Int16 => 2,
        GgufValueType.UInt32 or GgufValueType.Int32 or GgufValueType.Float32 => 4,
        _ => 8,
    };

    private static uint ReadAlignment(GgufMetadata metadata)
    {
        if (!metadata.TryGetUInt32(AlignmentKey, out uint alignment))
        {
            return DefaultAlignment;
        }

        // The format requires a multiple of 8; a power of two keeps offset arithmetic exact.
        if (alignment < 8 || alignment > MaxAlignment || !uint.IsPow2(alignment))
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Metadata,
                $"metadata key '{AlignmentKey}' is {alignment}; it must be a power of two from 8 to {MaxAlignment}. The file is corrupt.");
        }

        return alignment;
    }

    private static void CheckCap(ulong value, ulong cap, string what)
    {
        if (value > cap)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.LimitExceeded,
                $"the {what} is {value}; the limit is {cap}. The file is corrupt or not a supported model.");
        }
    }

    // Keys are dot-separated, non-empty segments of a-z, 0-9, '_' and '-'. The format asks for lower_snake_case,
    // but architecture names such as "bitnet-b1.58" put '-' and digits into real keys.
    private static bool IsValidKey(string key)
    {
        if (key.Length == 0 || key[0] == '.' || key[^1] == '.' || key.Contains("..", StringComparison.Ordinal))
        {
            return false;
        }

        foreach (char c in key)
        {
            if (c is not ((>= 'a' and <= 'z') or (>= '0' and <= '9') or '_' or '-' or '.'))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>MN1001 for a file too short to hold a GGUF header.</summary>
    internal static ModelFileException TooShort(long length) => new(
        ModelFileErrorCodes.NotGguf,
        $"the file is {length} bytes long, too short for a GGUF header ({MinimumHeaderBytes} bytes). It is not a model file.");
}

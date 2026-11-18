using System.Buffers.Binary;
using System.Text;

namespace Minmini.Gguf;

/// <summary>
/// Reads little-endian values from a seekable stream, and checks every length against the bytes left in the
/// file before reading or allocating, so a corrupt or hostile count cannot cause a large allocation.
/// </summary>
/// <param name="stream">The file.</param>
/// <param name="limit">Optional absolute byte position reading may not pass, for a section with its own size budget.</param>
internal sealed class BoundedReader(Stream stream, long limit = long.MaxValue)
{
    private static readonly UTF8Encoding s_strictUtf8 = new(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);

    private readonly long _length = Math.Min(stream.Length, limit);
    private readonly bool _limitedBySection = limit < stream.Length;

    public long Position { get; private set; } = stream.Position;

    public long Remaining => _length - Position;

    /// <summary>Throws MN1003 unless <paramref name="bytes"/> more bytes are in the file.</summary>
    public void Require(ulong bytes, string what)
    {
        if (bytes > (ulong)Remaining)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.LimitExceeded,
                _limitedBySection
                    ? $"{what} at byte {Position} needs {bytes} bytes, past this section's limit of {_length} bytes. The file is not a supported model."
                    : $"{what} at byte {Position} needs {bytes} bytes, but the file has only {Remaining} left. " +
                      "The file is truncated or corrupt; download it again.");
        }
    }

    public byte ReadByte(string what)
    {
        Span<byte> buffer = stackalloc byte[1];
        Fill(buffer, what);
        return buffer[0];
    }

    public ushort ReadUInt16(string what)
    {
        Span<byte> buffer = stackalloc byte[2];
        Fill(buffer, what);
        return BinaryPrimitives.ReadUInt16LittleEndian(buffer);
    }

    public uint ReadUInt32(string what)
    {
        Span<byte> buffer = stackalloc byte[4];
        Fill(buffer, what);
        return BinaryPrimitives.ReadUInt32LittleEndian(buffer);
    }

    public ulong ReadUInt64(string what)
    {
        Span<byte> buffer = stackalloc byte[8];
        Fill(buffer, what);
        return BinaryPrimitives.ReadUInt64LittleEndian(buffer);
    }

    /// <summary>Reads a length-prefixed UTF-8 string of at most <paramref name="maxBytes"/> bytes.</summary>
    public string ReadString(ulong maxBytes, string what)
    {
        long start = Position;
        ulong length = ReadUInt64(what);
        if (length > maxBytes)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.LimitExceeded,
                $"{what} at byte {start} is {length} bytes long; the limit is {maxBytes}. The file is corrupt or not a supported model.");
        }

        Require(length, what);
        byte[] bytes = new byte[(int)length];
        Fill(bytes, what);
        try
        {
            return s_strictUtf8.GetString(bytes);
        }
        catch (DecoderFallbackException)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Metadata,
                $"{what} at byte {start} is not valid UTF-8. The file is corrupt; download it again.");
        }
    }

    /// <summary>Fills <paramref name="buffer"/> from the stream after checking the bytes are there.</summary>
    public void Fill(Span<byte> buffer, string what)
    {
        Require((ulong)buffer.Length, what);
        stream.ReadExactly(buffer);
        Position += buffer.Length;
    }
}

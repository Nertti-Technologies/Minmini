namespace Minmini.Gguf;

/// <summary>
/// Reads the tensor directory that follows the header and checks it against the file: names, shapes, types, and
/// that the tensors tile the data section exactly, so every later read of tensor data is in bounds.
/// </summary>
internal static class GgufTensorDirectoryReader
{
    // The format's limit on tensor names.
    private const ulong MaxNameBytes = 64;

    private const uint MaxDimensions = 4;

    /// <summary>Reads the directory; <paramref name="stream"/> must be the same file the header came from.</summary>
    public static IReadOnlyList<TensorInfo> Read(Stream stream, GgufHeader header)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(header);

        stream.Position = header.TensorDirectoryOffset;
        var reader = new BoundedReader(stream);
        var entries = new List<(string Name, TensorType Type, long[] Shape, long Elements, ulong Offset)>(header.TensorCount);
        var names = new HashSet<string>(StringComparer.Ordinal);

        for (int i = 0; i < header.TensorCount; i++)
        {
            string name = reader.ReadString(MaxNameBytes, $"tensor name {i}");
            // Real names are printable ASCII. Allowing nothing else keeps names quoted in messages free of control,
            // direction-changing and invisible characters that could disguise a log line.
            if (name.Length == 0 || !name.All(c => c is >= '!' and <= '~'))
            {
                throw Shape($"tensor {i} has an empty name or one with characters other than printable ASCII. The file is corrupt.");
            }

            if (!names.Add(name))
            {
                throw Shape($"tensor '{name}' appears more than once. The file is corrupt.");
            }

            uint dimensions = reader.ReadUInt32($"dimension count of '{name}'");
            if (dimensions is 0 or > MaxDimensions)
            {
                throw Shape($"tensor '{name}' has {dimensions} dimensions; 1 to {MaxDimensions} are allowed. The file is corrupt.");
            }

            long[] shape = new long[dimensions];
            long elements = 1;
            for (int d = 0; d < shape.Length; d++)
            {
                ulong size = reader.ReadUInt64($"dimension {d} of '{name}'");
                if (size == 0 || size > long.MaxValue)
                {
                    throw Shape($"tensor '{name}' dimension {d} is {size}. The file is corrupt.");
                }

                shape[d] = (long)size;
                try
                {
                    elements = checked(elements * shape[d]);
                }
                catch (OverflowException)
                {
                    throw Shape($"tensor '{name}' has more elements than can be addressed. The file is corrupt.");
                }
            }

            uint typeCode = reader.ReadUInt32($"type of '{name}'");
            TensorType type = typeCode switch
            {
                (uint)TensorType.F32 => TensorType.F32,
                (uint)TensorType.F16 => TensorType.F16,
                (uint)TensorType.I2S => TensorType.I2S,
                _ => throw new ModelFileException(
                    ModelFileErrorCodes.UnexpectedTensorType,
                    $"tensor '{name}' has type code {typeCode}, which no supported model uses (expected F32, F16 or I2_S). Use the published BitNet b1.58 GGUF file."),
            };

            // I2_S packs each row in blocks of 128 weights, so a row must be whole blocks.
            if (type == TensorType.I2S && shape[0] % I2SWeights.BlockElements != 0)
            {
                throw Shape($"tensor '{name}' is I2_S with rows of {shape[0]} weights, not a multiple of {I2SWeights.BlockElements}. The file is corrupt.");
            }

            // A count that fits in a long can still overflow once multiplied by the bytes per element.
            long tensorBytes;
            try
            {
                tensorBytes = TensorInfo.ByteLengthOf(type, elements);
            }
            catch (OverflowException)
            {
                throw Shape($"tensor '{name}' is larger than can be addressed. The file is corrupt.");
            }

            // Tensors are copied whole into arrays. The largest in the official file, the embedding, is 656,670,720
            // bytes (128,256 x 2,560 x 2), about a third of the limit. The forward pass indexes the embedding in int
            // because of this cap; raising it means revisiting the checked offsets in ForwardPass.LogitsJob.
            if (tensorBytes > Array.MaxLength)
            {
                throw new ModelFileException(
                    ModelFileErrorCodes.LimitExceeded,
                    $"tensor '{name}' is {tensorBytes} bytes; at most {Array.MaxLength} are supported. The file is not a supported model.");
            }

            ulong offset = reader.ReadUInt64($"offset of '{name}'");
            entries.Add((name, type, shape, elements, offset));
        }

        long dataStart = AlignUp(reader.Position, header.Alignment);
        long fileLength = stream.Length;
        if (entries.Count > 0 && dataStart > fileLength)
        {
            throw Layout($"tensor data would start at byte {dataStart}, past the end of the file ({fileLength} bytes).");
        }

        var tensors = new List<TensorInfo>(entries.Count);
        foreach ((string name, TensorType type, long[] shape, long elements, ulong offset) in entries)
        {
            long byteLength = TensorInfo.ByteLengthOf(type, elements);
            if (offset % header.Alignment != 0)
            {
                throw Layout($"tensor '{name}' starts at data offset {offset}, which is not a multiple of the alignment {header.Alignment}.");
            }

            // dataStart is at most the file length (checked above), so neither difference is negative, and both
            // terms are below the file length once checked, so the sums cannot overflow.
            if (offset > (ulong)(fileLength - dataStart) || byteLength > fileLength - dataStart - (long)offset)
            {
                throw Layout($"tensor '{name}' ({byteLength} bytes at data offset {offset}) extends past the end of the file.");
            }

            tensors.Add(new TensorInfo(name, type, Array.AsReadOnly(shape), elements, dataStart + (long)offset, byteLength));
        }

        CheckTiling(tensors, dataStart, fileLength, header.Alignment);
        return tensors;
    }

    /// <summary>
    /// Tensors must not overlap, may be separated only by alignment padding, and the last must end exactly at the end
    /// of the file, as it does in the published model.
    /// </summary>
    private static void CheckTiling(List<TensorInfo> tensors, long dataStart, long fileLength, uint alignment)
    {
        if (tensors.Count == 0)
        {
            return;
        }

        long expected = dataStart;
        long end = dataStart;
        foreach (TensorInfo tensor in tensors.OrderBy(t => t.FileOffset))
        {
            if (tensor.FileOffset < expected)
            {
                throw Layout($"tensor '{tensor.Name}' overlaps the tensor before it.");
            }

            if (tensor.FileOffset - expected >= alignment)
            {
                throw Layout($"there are {tensor.FileOffset - expected} unused bytes before tensor '{tensor.Name}'; only alignment padding is allowed.");
            }

            end = tensor.FileOffset + tensor.ByteLength;
            expected = AlignUp(end, alignment);
        }

        if (end != fileLength)
        {
            throw Layout($"the file has {fileLength - end} bytes after the last tensor.");
        }
    }

    private static long AlignUp(long value, uint alignment) => (value + alignment - 1) / alignment * alignment;

    private static ModelFileException Shape(string message) => new(ModelFileErrorCodes.TensorShape, message);

    private static ModelFileException Layout(string message) =>
        new(ModelFileErrorCodes.TensorLayout, message + " The file is corrupt; download it again.");
}

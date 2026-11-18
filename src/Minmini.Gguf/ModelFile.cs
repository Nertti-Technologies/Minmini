using System.Runtime.InteropServices;

namespace Minmini.Gguf;

/// <summary>Opens BitNet b1.58 GGUF model files.</summary>
internal static class ModelFile
{
    /// <summary>
    /// Validates the file completely (header, metadata, tensor directory and layout) and keeps it open read-only for
    /// <see cref="IModelFile.CopyTensor"/>. Throws <see cref="ModelFileException"/> on any problem.
    /// </summary>
    /// <remarks>
    /// Tensors are read with positioned reads rather than through a memory mapping (decision 23): if another process
    /// shortens the file after validation, a read comes back short and becomes MN1009, where a mapped read would end
    /// the process.
    /// </remarks>
    public static IModelFile Open(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        FileStream? stream = null;
        try
        {
            stream = OpenRegularFile(path);
            (BitNetHyperparameters hyperparameters, TokenizerMetadata tokenizer, IReadOnlyList<TensorInfo> tensors) = Validate(stream);
            var model = new ReadOnlyModelFile(stream, hyperparameters, tokenizer, tensors);
            stream = null;
            return model;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            throw ReadFailed(ex);
        }
        finally
        {
            stream?.Dispose();
        }
    }

    /// <summary>
    /// Opens a model file for reading. Opening a named pipe blocks until something writes to it, and devices never
    /// end; both report length 0, so the final target of any symbolic link is checked first and anything shorter than
    /// a GGUF header is refused as MN1001 without opening it (P1-R3c, P2 security M2). The stream's own length is
    /// checked again after opening, so a file swapped in between is still validated. Callers map I/O errors.
    /// </summary>
    internal static FileStream OpenRegularFile(string path)
    {
        var info = new FileInfo(path);
        FileSystemInfo target = info.LinkTarget is null ? info : info.ResolveLinkTarget(returnFinalTarget: true) ?? info;
        if (target is FileInfo { Exists: true } file && file.Length < GgufHeaderReader.MinimumHeaderBytes)
        {
            throw GgufHeaderReader.TooShort(file.Length);
        }

        return new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1 << 16, FileOptions.SequentialScan);
    }

    /// <summary>Runs every check on a seekable stream.</summary>
    internal static (BitNetHyperparameters Hyperparameters, TokenizerMetadata Tokenizer, IReadOnlyList<TensorInfo> Tensors) Validate(Stream stream)
    {
        GgufHeader header = GgufHeaderReader.Read(stream);
        BitNetHyperparameters hyperparameters = BitNetHyperparameters.FromMetadata(header.Metadata);
        TokenizerMetadata tokenizer = TokenizerMetadata.FromMetadata(header.Metadata, hyperparameters.VocabularySize);
        IReadOnlyList<TensorInfo> tensors = GgufTensorDirectoryReader.Read(stream, header);
        BitNetTensorLayout.Validate(hyperparameters, tensors);
        return (hyperparameters, tokenizer, tensors);
    }

    internal static ModelFileException ReadFailed(Exception ex) => new(
        ModelFileErrorCodes.Io,
        $"the model file could not be read: {ex.Message} Check that the file exists and is readable.",
        ex);

    private sealed class ReadOnlyModelFile(FileStream stream, BitNetHyperparameters hyperparameters, TokenizerMetadata tokenizer, IReadOnlyList<TensorInfo> tensors) : IModelFile
    {
        private readonly Dictionary<string, TensorInfo> _byName = tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);

        public BitNetHyperparameters Hyperparameters { get; } = hyperparameters;

        public TokenizerMetadata Tokenizer { get; } = tokenizer;

        public IReadOnlyList<TensorInfo> Tensors { get; } = tensors;

        public TensorInfo GetTensor(string name) =>
            _byName.TryGetValue(name, out TensorInfo? tensor)
                ? tensor
                : throw new ModelFileException(ModelFileErrorCodes.TensorShape, $"the model file has no tensor '{name}'. Tensor names follow the BitNet b1.58 layout, for example 'blk.0.attn_q.weight'.");

        public void CopyTensor(TensorInfo tensor, Span<byte> destination)
        {
            ArgumentNullException.ThrowIfNull(tensor);
            if (!_byName.TryGetValue(tensor.Name, out TensorInfo? own) || !own.Equals(tensor))
            {
                throw new ArgumentException("The tensor does not belong to this model file.", nameof(tensor));
            }

            if (destination.Length != tensor.ByteLength)
            {
                throw new ArgumentException($"The destination is {destination.Length} bytes; the tensor is {tensor.ByteLength}.", nameof(destination));
            }

            long offset = tensor.FileOffset;
            Span<byte> remaining = destination;
            try
            {
                while (!remaining.IsEmpty)
                {
                    int read = RandomAccess.Read(stream.SafeFileHandle, remaining, offset);
                    if (read == 0)
                    {
                        throw Shortened(tensor);
                    }

                    remaining = remaining[read..];
                    offset += read;
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                throw ReadFailed(ex);
            }

            CheckFinite(tensor, destination);
        }

        public void Dispose() => stream.Dispose();
    }

    /// <summary>MN1009 for a tensor the file ended before.</summary>
    internal static ModelFileException Shortened(TensorInfo tensor) => new(
        ModelFileErrorCodes.Io,
        $"tensor '{tensor.Name}' could not be read in full: the file became shorter after it was opened. Do not change a model file while it is in use.");

    // Float tensors scale every activation they touch, so one NaN or infinity turns every logit into NaN.
    internal static void CheckFinite(TensorInfo tensor, ReadOnlySpan<byte> bytes)
    {
        bool finite = tensor.Type switch
        {
            TensorType.F32 => AllFinite(MemoryMarshal.Cast<byte, float>(bytes)),
            TensorType.F16 => AllFinite(MemoryMarshal.Cast<byte, Half>(bytes)),
            _ => true,
        };

        if (!finite)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.TensorData,
                $"tensor '{tensor.Name}' holds a value that is not a finite number. The file is corrupt; download it again.");
        }
    }

    private static bool AllFinite(ReadOnlySpan<float> values)
    {
        foreach (float value in values)
        {
            if (!float.IsFinite(value))
            {
                return false;
            }
        }

        return true;
    }

    private static bool AllFinite(ReadOnlySpan<Half> values)
    {
        foreach (Half value in values)
        {
            if (!Half.IsFinite(value))
            {
                return false;
            }
        }

        return true;
    }
}

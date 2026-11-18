using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;

namespace Minmini.Gguf;

/// <summary>Opens BitNet b1.58 GGUF model files.</summary>
public static class ModelFile
{
    /// <summary>
    /// Validates the file completely (header, metadata, tensor directory and layout), then maps it read-only.
    /// Nothing is mapped unless every check passes. Throws <see cref="ModelFileException"/> on any problem.
    /// </summary>
    public static IModelFile Open(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        FileStream? stream = null;
        try
        {
            stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1 << 16, FileOptions.SequentialScan);
            (BitNetHyperparameters hyperparameters, IReadOnlyList<TensorInfo> tensors) = Validate(stream);

            // The mapping takes ownership of the stream; length must match what was validated.
            var mapping = MemoryMappedFile.CreateFromFile(stream, mapName: null, capacity: 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: false);
            stream = null;
            return new MappedModelFile(mapping, hyperparameters, tensors);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Io,
                $"the model file could not be read: {ex.Message} Check that the file exists and is readable.",
                ex);
        }
        finally
        {
            stream?.Dispose();
        }
    }

    /// <summary>Runs every check on a seekable stream without mapping anything.</summary>
    internal static (BitNetHyperparameters Hyperparameters, IReadOnlyList<TensorInfo> Tensors) Validate(Stream stream)
    {
        GgufHeader header = GgufHeaderReader.Read(stream);
        BitNetHyperparameters hyperparameters = BitNetHyperparameters.FromMetadata(header.Metadata);
        IReadOnlyList<TensorInfo> tensors = GgufTensorDirectoryReader.Read(stream, header);
        BitNetTensorLayout.Validate(hyperparameters, tensors);
        return (hyperparameters, tensors);
    }

    private sealed class MappedModelFile : IModelFile
    {
        private readonly MemoryMappedFile _mapping;
        private readonly MemoryMappedViewAccessor _view;
        private readonly Dictionary<string, TensorInfo> _byName;

        public MappedModelFile(MemoryMappedFile mapping, BitNetHyperparameters hyperparameters, IReadOnlyList<TensorInfo> tensors)
        {
            _mapping = mapping;
            try
            {
                _view = mapping.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            }
            catch
            {
                mapping.Dispose();
                throw;
            }

            Hyperparameters = hyperparameters;
            Tensors = tensors;
            _byName = tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        }

        public BitNetHyperparameters Hyperparameters { get; }

        public IReadOnlyList<TensorInfo> Tensors { get; }

        public SafeBuffer Data => _view.SafeMemoryMappedViewHandle;

        public TensorInfo GetTensor(string name) =>
            _byName.TryGetValue(name, out TensorInfo? tensor)
                ? tensor
                : throw new ModelFileException(ModelFileErrorCodes.TensorShape, $"the model file has no tensor '{name}'.");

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

            // The view starts at file offset 0, which is page-aligned, so buffer offsets equal file offsets.
            Data.ReadSpan((ulong)tensor.FileOffset, destination);
        }

        public void Dispose()
        {
            _view.Dispose();
            _mapping.Dispose();
        }
    }
}

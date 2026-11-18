using System.Security.Cryptography;

namespace Minmini.Gguf;

/// <summary>Returns the buffer a tensor's bytes are read into: exactly <see cref="TensorInfo.ByteLength"/> long.</summary>
internal delegate Span<byte> TensorDestination(TensorInfo tensor);

/// <summary>
/// Reads a model file once, from start to end, through one handle, and hashes every byte as it is read: the header and
/// directory are validated from the bytes being hashed, and each tensor is read straight into its destination and
/// hashed there. The SHA-256 returned by <see cref="ReadTensors"/> is therefore the hash of exactly the bytes used,
/// even if the file is changed while it is read (decision 27). Not thread-safe.
/// </summary>
internal sealed class ModelFileReader : IDisposable
{
    private readonly HashingReadStream _stream;
    private bool _read;

    private ModelFileReader(HashingReadStream stream, BitNetHyperparameters hyperparameters, TokenizerMetadata tokenizer, IReadOnlyList<TensorInfo> tensors)
    {
        _stream = stream;
        Hyperparameters = hyperparameters;
        Tokenizer = tokenizer;
        Tensors = tensors;
    }

    /// <summary>Model dimensions from the file's metadata.</summary>
    public BitNetHyperparameters Hyperparameters { get; }

    /// <summary>The vocabulary, merges and tokenizer settings from the file's metadata.</summary>
    public TokenizerMetadata Tokenizer { get; }

    /// <summary>Every tensor, in the order their data lies in the file.</summary>
    public IReadOnlyList<TensorInfo> Tensors { get; }

    /// <summary>The file's length in bytes when it was opened.</summary>
    public long Length => _stream.Length;

    /// <summary>
    /// Opens the file and validates its header, metadata, tensor directory and layout, as
    /// <see cref="ModelFile.Open"/> does. Throws <see cref="ModelFileException"/> on any problem.
    /// </summary>
    public static ModelFileReader Open(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        HashingReadStream? stream = null;
        try
        {
            stream = new HashingReadStream(ModelFile.OpenRegularFile(path));
            (BitNetHyperparameters hyperparameters, TokenizerMetadata tokenizer, IReadOnlyList<TensorInfo> tensors) = ModelFile.Validate(stream);
            var reader = new ModelFileReader(stream, hyperparameters, tokenizer, [.. tensors.OrderBy(t => t.FileOffset)]);
            stream = null;
            return reader;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            throw ModelFile.ReadFailed(ex);
        }
        finally
        {
            stream?.Dispose();
        }
    }

    /// <summary>
    /// Reads every tensor, in file order, into the buffer <paramref name="destination"/> returns for it, checks F32 and
    /// F16 values are finite (MN1010), and returns the lower-case hex SHA-256 of the whole file. Can be called once.
    /// A file that ends early is MN1009.
    /// </summary>
    public string ReadTensors(TensorDestination destination, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(destination);
        ObjectDisposedException.ThrowIf(_stream.IsDisposed, this);
        if (_read)
        {
            throw new InvalidOperationException("The tensors have already been read.");
        }

        _read = true;
        try
        {
            foreach (TensorInfo tensor in Tensors)
            {
                cancellationToken.ThrowIfCancellationRequested();

                // Alignment padding before the tensor is read and hashed too: every byte of the file is covered.
                _stream.Position = tensor.FileOffset;
                Span<byte> buffer = destination(tensor);
                if (buffer.Length != tensor.ByteLength)
                {
                    throw new ArgumentException($"The destination for '{tensor.Name}' is {buffer.Length} bytes; the tensor is {tensor.ByteLength}.", nameof(destination));
                }

                if (_stream.ReadAtLeast(buffer, buffer.Length, throwOnEndOfStream: false) != buffer.Length)
                {
                    throw ModelFile.Shortened(tensor);
                }

                ModelFile.CheckFinite(tensor, buffer);
            }

            return _stream.FinishHash();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            throw ModelFile.ReadFailed(ex);
        }
    }

    /// <inheritdoc />
    public void Dispose() => _stream.Dispose();

    /// <summary>
    /// A read-only view of a file that hashes every byte it returns, and only moves forward: setting the position
    /// ahead reads and hashes the bytes skipped, and moving back is refused, so the hash covers each byte once, in order.
    /// </summary>
    private sealed class HashingReadStream(FileStream file) : Stream
    {
        private readonly IncrementalHash _sha256 = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        private readonly long _length = file.Length;
        private long _position;

        public bool IsDisposed { get; private set; }

        public override bool CanRead => true;

        public override bool CanSeek => true;

        public override bool CanWrite => false;

        public override long Length => _length;

        public override long Position
        {
            get => _position;
            set => Skip(value);
        }

        public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

        public override int Read(Span<byte> buffer)
        {
            int read = file.Read(buffer);
            _sha256.AppendData(buffer[..read]);
            _position += read;
            return read;
        }

        public override long Seek(long offset, SeekOrigin origin)
        {
            Skip(origin switch
            {
                SeekOrigin.Begin => offset,
                SeekOrigin.Current => _position + offset,
                _ => _length + offset,
            });
            return _position;
        }

        public string FinishHash()
        {
            // Bytes after the last tensor are refused by validation, so this hashes nothing for a valid file; it keeps
            // the hash a hash of the whole file as opened regardless.
            Skip(_length);
            return Convert.ToHexStringLower(_sha256.GetHashAndReset());
        }

        public override void Flush()
        {
        }

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        protected override void Dispose(bool disposing)
        {
            if (disposing && !IsDisposed)
            {
                IsDisposed = true;
                file.Dispose();
                _sha256.Dispose();
            }

            base.Dispose(disposing);
        }

        private void Skip(long target)
        {
            if (target < _position)
            {
                throw new InvalidOperationException("The model file is read in one pass; it cannot move back.");
            }

            Span<byte> scratch = stackalloc byte[4096];
            while (_position < target)
            {
                if (Read(scratch[..(int)Math.Min(scratch.Length, target - _position)]) == 0)
                {
                    throw new EndOfStreamException("The model file ended before the expected position.");
                }
            }
        }
    }
}

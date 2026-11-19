namespace Minmini;

/// <summary>
/// Attention keys and values of earlier positions, per transformer block, in half precision as the reference keeps
/// them. Storage grows by doubling up to <see cref="MaxLength"/>, so memory follows the tokens actually processed.
/// Positions are reserved (one, or a batch of several, decision 52), written block by block and counted only by
/// <see cref="Commit"/>, so a token or batch that fails part way leaves the cache as it was. <see cref="Rewind"/> drops later positions, so a conversation can reuse the prompt
/// prefix it shares with the previous turn. The order reserve, write, commit is enforced: writing or committing
/// without a reservation throws. Reserving again before a commit reuses the same position, which is how
/// the next token overwrites one that failed. Not thread-safe: one cache per sequence.
/// </summary>
internal sealed class KeyValueCache
{
    /// <summary>
    /// Positions held before the first growth: 256 x 640 x 2 bytes x 2 x 30 blocks is 19.7 MB for the official
    /// model, where the full 4,096-token context would be 315 MB.
    /// </summary>
    public const int DefaultInitialCapacity = 256;

    private readonly Half[][] _keys;
    private readonly Half[][] _values;
    private int _reserved;

    /// <param name="blockCount">Transformer blocks.</param>
    /// <param name="width">Key (and value) values per position: head dimension times key/value heads.</param>
    /// <param name="maxLength">Most positions the cache will hold. width x maxLength must fit in one array, which
    /// the model file's validation guarantees for the model's context length.</param>
    /// <param name="initialCapacity">Positions held before the first growth.</param>
    public KeyValueCache(int blockCount, int width, int maxLength, int initialCapacity = DefaultInitialCapacity)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(blockCount, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(width, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxLength, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(initialCapacity, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan((long)width * maxLength, Array.MaxLength, nameof(maxLength));
        Width = width;
        MaxLength = maxLength;
        Capacity = Math.Min(initialCapacity, maxLength);
        _keys = new Half[blockCount][];
        _values = new Half[blockCount][];
        for (int b = 0; b < blockCount; b++)
        {
            _keys[b] = new Half[Capacity * width];
            _values[b] = new Half[Capacity * width];
        }
    }

    public int Width { get; }

    public int MaxLength { get; }

    /// <summary>Committed positions.</summary>
    public int Length { get; private set; }

    /// <summary>Positions the storage holds before it next grows.</summary>
    public int Capacity { get; private set; }

    /// <summary>Bytes held by the key and value arrays.</summary>
    public long AllocatedBytes => 2L * _keys.Length * Capacity * Width * sizeof(short);

    /// <summary>Makes room for the position after the last committed one; throws if the cache is full.</summary>
    public void Reserve() => Reserve(1);

    /// <summary>
    /// Makes room for the <paramref name="count"/> positions after the last committed one; throws if they do not fit
    /// in the context.
    /// </summary>
    public void Reserve(int count)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);

        // Dropped first, so a refused or failed reservation never leaves an earlier one to be committed.
        _reserved = 0;
        if (Length > MaxLength - count)
        {
            throw new InvalidOperationException($"The sequence has reached the context length of {MaxLength} tokens.");
        }

        if (Length + count > Capacity)
        {
            int capacity = Capacity;
            while (Length + count > capacity)
            {
                capacity = (int)Math.Min(2L * capacity, MaxLength);
            }

            // Capacity is raised only once every array has grown, so running out of memory part way leaves it true.
            for (int b = 0; b < _keys.Length; b++)
            {
                Array.Resize(ref _keys[b], capacity * Width);
                Array.Resize(ref _values[b], capacity * Width);
            }

            Capacity = capacity;
        }

        _reserved = count;
    }

    /// <summary>Writes one block's key and value for the first reserved position, rounding to half precision.</summary>
    public void Write(int block, ReadOnlySpan<float> key, ReadOnlySpan<float> value) => Write(block, 0, key, value);

    /// <summary>Writes one block's key and value for reserved position <paramref name="offset"/> of the batch.</summary>
    public void Write(int block, int offset, ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        if (key.Length != Width || value.Length != Width)
        {
            throw new ArgumentException($"Keys and values are {Width} values per position.");
        }

        ThrowIfNotReserved();
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(offset, _reserved);
        Span<Half> keys = _keys[block].AsSpan((Length + offset) * Width, Width);
        Span<Half> values = _values[block].AsSpan((Length + offset) * Width, Width);
        for (int i = 0; i < Width; i++)
        {
            keys[i] = (Half)key[i];
            values[i] = (Half)value[i];
        }
    }

    /// <summary>Keys of the committed positions and the reserved ones if any, [position, width].</summary>
    public ReadOnlySpan<Half> Keys(int block) => _keys[block].AsSpan(0, Held * Width);

    /// <summary>Values of the committed positions and the reserved ones if any, [position, width].</summary>
    public ReadOnlySpan<Half> Values(int block) => _values[block].AsSpan(0, Held * Width);

    /// <summary>Counts the reserved positions, once every block has written them.</summary>
    public void Commit()
    {
        ThrowIfNotReserved();
        Length += _reserved;
        _reserved = 0;
    }

    /// <summary>Drops positions from <paramref name="length"/> on. Storage is kept for reuse.</summary>
    public void Rewind(int length)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(length, Length);
        Length = length;
        _reserved = 0;
    }

    private int Held => Length + _reserved;

    private void ThrowIfNotReserved()
    {
        if (_reserved == 0)
        {
            throw new InvalidOperationException("Reserve the position before writing or committing it.");
        }
    }
}

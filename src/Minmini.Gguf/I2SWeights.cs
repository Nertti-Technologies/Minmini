using System.Buffers.Binary;

namespace Minmini.Gguf;

/// <summary>
/// Reads the I2_S ternary format: 2 bits per weight, packed in blocks of 128 weights per 32 bytes, rows back to back,
/// followed by a 32-byte block whose first 4 bytes are the tensor's single float32 scale. A weight's value is
/// its ternary digit (-1, 0 or +1) times the scale.
/// </summary>
/// <remarks>
/// Layout of the published model file, from the reference converter's quantizer (MIT): within a block, byte k holds
/// weights k (bits 7-6), k + 32 (bits 5-4), k + 64 (bits 3-2) and k + 96 (bits 1-0); codes 0, 1, 2 mean -1, 0, +1.
/// Code 3 is never written, so it is rejected as corrupt data. The other 28 bytes of the scale block are undefined.
/// </remarks>
internal static class I2SWeights
{
    /// <summary>Weights per packed block.</summary>
    public const int BlockElements = 128;

    /// <summary>Bytes per packed block.</summary>
    public const int BlockBytes = 32;

    /// <summary>
    /// Largest accepted weight scale. Estimate: the scale is the tensor's mean absolute weight before ternarisation,
    /// 1.794 for the official file's blk.0.attn_k; this cap, the largest half-precision value, keeps rescaled outputs
    /// far from float overflow.
    /// </summary>
    public const float MaxScale = 65_504f;

    /// <summary>Reads the tensor's scale; throws MN1010 unless it is finite and positive.</summary>
    /// <param name="tensorBytes">All of the tensor's bytes, as <see cref="TensorInfo.ByteLength"/> long.</param>
    /// <param name="name">Tensor name, for the error message.</param>
    public static float ReadScale(ReadOnlySpan<byte> tensorBytes, string name)
    {
        long packedBytes = tensorBytes.Length - TensorInfo.I2SScaleBlockBytes;
        if (packedBytes < 0)
        {
            throw new ArgumentException("The span is shorter than the scale block.", nameof(tensorBytes));
        }

        float scale = BinaryPrimitives.ReadSingleLittleEndian(tensorBytes[(int)packedBytes..]);
        if (!float.IsFinite(scale) || scale <= 0f || scale > MaxScale)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.TensorData,
                $"tensor '{name}' has scale {scale}; it must be a positive number no larger than {MaxScale}. The file is corrupt; download it again.");
        }

        return scale;
    }

    /// <summary>Throws MN1010 if any 2-bit code in <paramref name="packed"/> is 3, the one value the format never writes.</summary>
    /// <param name="packed">Packed weights, without the scale block.</param>
    /// <param name="name">Tensor name, for the error message.</param>
    public static void ValidateCodes(ReadOnlySpan<byte> packed, string name)
    {
        foreach (byte b in packed)
        {
            // A 2-bit field is 3 exactly when both of its bits are set.
            if ((b & (b >> 1) & 0b0101_0101) != 0)
            {
                throw new ModelFileException(
                    ModelFileErrorCodes.TensorData,
                    $"tensor '{name}' holds the invalid ternary code 3. The file is corrupt; download it again.");
            }
        }
    }

    /// <summary>
    /// Unpacks one row of ternary digits (-1, 0, +1) into <paramref name="destination"/>, whose length is the row
    /// length, a multiple of <see cref="BlockElements"/>. Throws MN1010 on code 3.
    /// </summary>
    /// <param name="packedRow">The row's packed bytes: row length / 4.</param>
    /// <param name="destination">Receives one digit per weight.</param>
    /// <param name="name">Tensor name, for the error message.</param>
    public static void UnpackRow(ReadOnlySpan<byte> packedRow, Span<sbyte> destination, string name)
    {
        if (destination.Length % BlockElements != 0)
        {
            throw new ArgumentException($"The row length {destination.Length} is not a multiple of {BlockElements}.", nameof(destination));
        }

        if (packedRow.Length != destination.Length / 4)
        {
            throw new ArgumentException($"A row of {destination.Length} weights needs {destination.Length / 4} packed bytes, not {packedRow.Length}.", nameof(packedRow));
        }

        for (int block = 0; block < destination.Length / BlockElements; block++)
        {
            ReadOnlySpan<byte> source = packedRow.Slice(block * BlockBytes, BlockBytes);
            Span<sbyte> target = destination.Slice(block * BlockElements, BlockElements);
            for (int k = 0; k < BlockBytes; k++)
            {
                byte b = source[k];
                for (int group = 0; group < 4; group++)
                {
                    int code = (b >> (6 - (2 * group))) & 3;
                    if (code == 3)
                    {
                        throw new ModelFileException(
                            ModelFileErrorCodes.TensorData,
                            $"tensor '{name}' holds the invalid ternary code 3. The file is corrupt; download it again.");
                    }

                    target[(group * BlockBytes) + k] = (sbyte)(code - 1);
                }
            }
        }
    }
}

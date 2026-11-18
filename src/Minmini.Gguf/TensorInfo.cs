namespace Minmini.Gguf;

/// <summary>Tensor storage formats a supported model file may contain. Values are the on-disk type codes.</summary>
/// <remarks>
/// The codes come from the reference converter, not from the general GGUF type table: 36 is its ternary format,
/// and the general table now uses some of its other codes for different formats, so no other code is accepted.
/// </remarks>
internal enum TensorType
{
    /// <summary>32-bit floats.</summary>
    F32 = 0,

    /// <summary>16-bit floats.</summary>
    F16 = 1,

    /// <summary>Ternary weights, 2 bits each, followed by a 32-byte block holding the scale.</summary>
    I2S = 36,
}

/// <summary>One validated entry of the tensor directory.</summary>
/// <param name="Name">Tensor name, for example <c>blk.0.attn_q.weight</c>.</param>
/// <param name="Type">Storage format.</param>
/// <param name="Shape">Dimensions in file order: the first is the row length.</param>
/// <param name="ElementCount">Product of the dimensions.</param>
/// <param name="FileOffset">Byte offset of the tensor's data from the start of the file.</param>
/// <param name="ByteLength">Size of the tensor's data in bytes.</param>
/// <remarks>
/// Only instances from <see cref="IModelFile.Tensors"/> describe a validated file. The constructor checks nothing;
/// <see cref="IModelFile.CopyTensor"/> refuses any tensor that is not equal to one of the file's own.
/// </remarks>
internal sealed record TensorInfo(string Name, TensorType Type, IReadOnlyList<long> Shape, long ElementCount, long FileOffset, long ByteLength)
{
    /// <summary>Bytes a tensor of this type and element count occupies.</summary>
    public static long ByteLengthOf(TensorType type, long elementCount) => type switch
    {
        TensorType.F32 => checked(elementCount * 4),
        TensorType.F16 => checked(elementCount * 2),
        TensorType.I2S => checked((elementCount / 4) + I2SScaleBlockBytes),
        _ => throw new ArgumentOutOfRangeException(nameof(type), type, "Unsupported tensor type."),
    };

    /// <summary>Size of the block after the packed ternary weights that holds the scale.</summary>
    public const int I2SScaleBlockBytes = 32;
}

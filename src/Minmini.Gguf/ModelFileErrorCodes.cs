namespace Minmini.Gguf;

/// <summary>
/// Stable codes for rejected model files (the MN1xxx range). A code is never reused for a different meaning.
/// </summary>
public static class ModelFileErrorCodes
{
    /// <summary>Not a GGUF file: the magic bytes are wrong or the file is too short to hold a header.</summary>
    public const string NotGguf = "MN1001";

    /// <summary>Unsupported GGUF version or byte order.</summary>
    public const string UnsupportedVersion = "MN1002";

    /// <summary>A count, length or size exceeds its cap or the bytes left in the file.</summary>
    public const string LimitExceeded = "MN1003";

    /// <summary>A tensor has an unexpected type.</summary>
    public const string UnexpectedTensorType = "MN1004";

    /// <summary>A tensor is missing, duplicated, unexpected, or has the wrong shape.</summary>
    public const string TensorShape = "MN1005";

    /// <summary>A tensor offset is misaligned, out of bounds, overlapping, or leaves a gap.</summary>
    public const string TensorLayout = "MN1006";

    /// <summary>A metadata key is missing, malformed, duplicated, of the wrong type, or out of range.</summary>
    public const string Metadata = "MN1007";

    /// <summary>The model architecture is not supported.</summary>
    public const string UnsupportedArchitecture = "MN1008";

    /// <summary>
    /// The file could not be opened or read. The message includes the operating system's reason, which names the full
    /// path, so the user can tell which file failed (decision 32).
    /// </summary>
    public const string Io = "MN1009";

    /// <summary>Tensor data holds a value its format does not allow, such as an invalid ternary code or scale.</summary>
    public const string TensorData = "MN1010";

    /// <summary>
    /// The file is a valid model file but not one Minmini supports: its size or SHA-256 matches no entry in the shipped
    /// model manifest (ADR-004).
    /// </summary>
    public const string NotInManifest = "MN1011";
}

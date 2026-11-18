namespace Minmini.Gguf;

/// <summary>
/// A validated BitNet b1.58 model file, open read-only. Every tensor in <see cref="Tensors"/> lies inside the file
/// as it was when validated. Safe to read from several threads at once.
/// </summary>
internal interface IModelFile : IDisposable
{
    /// <summary>Model dimensions from the file's metadata.</summary>
    BitNetHyperparameters Hyperparameters { get; }

    /// <summary>The vocabulary, merges and tokenizer settings from the file's metadata.</summary>
    TokenizerMetadata Tokenizer { get; }

    /// <summary>Every tensor, in directory order.</summary>
    IReadOnlyList<TensorInfo> Tensors { get; }

    /// <summary>Returns the tensor with this name; throws MN1005 if the file has none.</summary>
    TensorInfo GetTensor(string name);

    /// <summary>
    /// Copies a tensor's bytes into <paramref name="destination"/>, which must be exactly its length. F32 and F16
    /// values are checked to be finite (MN1010 otherwise); a read that fails or comes back short is MN1009.
    /// </summary>
    void CopyTensor(TensorInfo tensor, Span<byte> destination);
}

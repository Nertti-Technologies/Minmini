using System.Runtime.InteropServices;

namespace Minmini.Gguf;

/// <summary>
/// A validated BitNet b1.58 model file, mapped read-only. Every tensor in <see cref="Tensors"/> lies inside the
/// file, so its bytes can be read without further bounds checks beyond those <see cref="SafeBuffer"/> performs.
/// </summary>
public interface IModelFile : IDisposable
{
    /// <summary>Model dimensions from the file's metadata.</summary>
    BitNetHyperparameters Hyperparameters { get; }

    /// <summary>Every tensor, in directory order.</summary>
    IReadOnlyList<TensorInfo> Tensors { get; }

    /// <summary>
    /// The whole file, mapped read-only. Tensor data starts at <see cref="TensorInfo.FileOffset"/>. Valid until the
    /// model file is disposed.
    /// </summary>
    SafeBuffer Data { get; }

    /// <summary>Returns the tensor with this name; throws MN1005 if the file has none.</summary>
    TensorInfo GetTensor(string name);

    /// <summary>Copies a tensor's bytes into <paramref name="destination"/>, which must be exactly its length.</summary>
    void CopyTensor(TensorInfo tensor, Span<byte> destination);
}

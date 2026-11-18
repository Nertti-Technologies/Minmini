namespace Minmini.Gguf;

/// <summary>
/// A model file was rejected. <see cref="Code"/> is stable across releases and says which rule the file broke;
/// the message names the offending item, what was expected, and what to do next. It never contains prompt text.
/// </summary>
public sealed class ModelFileException : Exception
{
    /// <summary>Creates the exception with a stable code from <see cref="ModelFileErrorCodes"/>.</summary>
    public ModelFileException(string code, string message)
        : base(message)
    {
        Code = code;
    }

    /// <summary>Creates the exception with a stable code and the I/O error that caused it.</summary>
    public ModelFileException(string code, string message, Exception innerException)
        : base(message, innerException)
    {
        Code = code;
    }

    /// <summary>The stable error code, for example <c>MN1001</c>.</summary>
    public string Code { get; }

    /// <inheritdoc />
    public override string ToString() => $"error {Code}: {base.ToString()}";
}

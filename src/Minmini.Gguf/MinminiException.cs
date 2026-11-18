namespace Minmini.Gguf;

/// <summary>
/// Base of every Minmini error a caller can cause or meet: one <c>catch</c> reads the stable <see cref="Code"/> of any
/// of them (decision 29). Messages say what was wrong and what to do; they never contain prompt or completion text.
/// They may contain local file paths (see MN1009), which can include a user name: treat messages as possibly holding
/// paths before logging or sending them anywhere.
/// </summary>
public abstract class MinminiException : Exception
{
    /// <summary>Creates the exception with a stable code.</summary>
    protected MinminiException(string code, string message)
        : base(message)
    {
        Code = code;
    }

    /// <summary>Creates the exception with a stable code and the error that caused it.</summary>
    protected MinminiException(string code, string message, Exception innerException)
        : base(message, innerException)
    {
        Code = code;
    }

    /// <summary>The stable error code, for example <c>MN1001</c>. Codes never change meaning once released.</summary>
    public string Code { get; }

    /// <inheritdoc />
    public override string ToString() => $"error {Code}: {base.ToString()}";
}

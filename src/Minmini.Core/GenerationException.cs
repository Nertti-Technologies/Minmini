namespace Minmini.Core;

/// <summary>Stable error codes for generation problems (MN4xxx). Codes never change meaning once released.</summary>
public static class GenerationErrorCodes
{
    /// <summary>A sampling option is outside its allowed range.</summary>
    public const string InvalidOptions = "MN4001";

    /// <summary>The prompt, or prompt and reply together, does not fit in the context length.</summary>
    public const string ContextFull = "MN4002";

    /// <summary>The model produced a logit that is not a finite number.</summary>
    public const string NonFiniteLogits = "MN4003";
}

/// <summary>
/// Generation could not continue. <see cref="Code"/> is stable across releases; the message says what was wrong and
/// what to do. It never contains prompt or completion text.
/// </summary>
public sealed class GenerationException : Exception
{
    /// <summary>Creates the exception with a stable code from <see cref="GenerationErrorCodes"/>.</summary>
    public GenerationException(string code, string message)
        : base(message)
    {
        Code = code;
    }

    /// <summary>The stable error code, for example <c>MN4001</c>.</summary>
    public string Code { get; }

    /// <inheritdoc />
    public override string ToString() => $"error {Code}: {base.ToString()}";
}

using Minmini.Gguf;

namespace Minmini;

/// <summary>Stable error codes for generation problems (MN4xxx). Codes never change meaning once released.</summary>
public static class GenerationErrorCodes
{
    /// <summary>
    /// An option is outside its allowed range: a <see cref="SamplingOptions"/> value, <see cref="GenerationOptions.MaxTokens"/>
    /// or <see cref="ModelOptions.ContextTokens"/>. The message names the option and its range.
    /// </summary>
    public const string InvalidOptions = "MN4001";

    /// <summary>
    /// The prompt, or prompt and reply together, does not fit in the context length. Tokens generated before the
    /// context filled have been delivered.
    /// </summary>
    public const string ContextFull = "MN4002";

    /// <summary>
    /// The model produced a logit that is not a finite number. Weights are checked at load, so this means values too
    /// large for float arithmetic: the file is corrupt or not a supported model.
    /// </summary>
    public const string NonFiniteLogits = "MN4003";

    /// <summary>
    /// A chat message holds something this text-only model cannot use, such as an image, audio, a tool call or tool
    /// result, or a role other than system, user and assistant. Nothing is dropped silently; the message names what.
    /// </summary>
    public const string UnsupportedContent = "MN4004";

    /// <summary>
    /// Generation was asked to continue past the end of the reply (<c>minmini bench --ignore-end</c>), but every text
    /// token scored the lowest possible value, so only an end token could follow: the file is corrupt or not a
    /// supported model (decision 61).
    /// </summary>
    public const string NoTextToken = "MN4005";
}

/// <summary>
/// Generation could not continue. <see cref="MinminiException.Code"/> is stable across releases; the message says what was wrong and
/// what to do. It never contains prompt or completion text.
/// </summary>
public sealed class GenerationException : MinminiException
{
    /// <summary>Creates the exception with a stable code from <see cref="GenerationErrorCodes"/>.</summary>
    public GenerationException(string code, string message)
        : base(code, message)
    {
    }
}

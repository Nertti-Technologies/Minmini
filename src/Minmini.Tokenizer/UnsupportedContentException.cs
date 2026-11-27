namespace Minmini.Tokenizer;

/// <summary>
/// Caller content the tokenizer cannot encode: text that is not well-formed UTF-16 (an unpaired surrogate) or a chat
/// role outside the enum. An <see cref="ArgumentException"/>, as before, so direct callers see no change; the
/// generation loop reports exactly this type as MN4004 and lets any other argument error through as the bug it is
/// (P4 top-up review n1).
/// </summary>
internal sealed class UnsupportedContentException(string message, string paramName) : ArgumentException(message, paramName);

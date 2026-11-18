using Minmini.Gguf;

namespace Minmini.Core;

/// <summary>Stable error codes for model downloads and the model cache (MN5xxx). Codes never change meaning once released.</summary>
public static class DownloadErrorCodes
{
    /// <summary>The repository is not one Minmini supports: it has no entry in the shipped manifest.</summary>
    public const string UnknownModel = "MN5001";

    /// <summary>
    /// The download was sent somewhere Minmini will not go: not HTTPS on the default port, a host outside the model
    /// hub's domains, or more than 5 redirects (decision 33).
    /// </summary>
    public const string RefusedLocation = "MN5002";

    /// <summary>The transfer failed: the server answered with an error status, the connection failed, or it stalled.</summary>
    public const string Transfer = "MN5003";

    /// <summary>
    /// The bytes received, or a cached copy, are not the file the manifest names: wrong length or SHA-256. The bad file
    /// has been deleted.
    /// </summary>
    public const string Checksum = "MN5004";

    /// <summary>The cache folder could not be created, written or resolved.</summary>
    public const string Cache = "MN5005";
}

/// <summary>
/// A model could not be downloaded or taken from the cache. <see cref="MinminiException.Code"/> is stable across
/// releases. Messages name hosts, never full URLs, and may contain the local cache path.
/// </summary>
public sealed class DownloadException : MinminiException
{
    /// <summary>Creates the exception with a stable code from <see cref="DownloadErrorCodes"/>.</summary>
    public DownloadException(string code, string message)
        : base(code, message)
    {
    }

    /// <summary>Creates the exception with a stable code and the error that caused it.</summary>
    public DownloadException(string code, string message, Exception innerException)
        : base(code, message, innerException)
    {
    }
}

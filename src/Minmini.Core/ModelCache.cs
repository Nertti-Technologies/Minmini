namespace Minmini.Core;

/// <summary>
/// The per-user folder that holds downloaded models, one file per manifest entry named by its SHA-256. Every path is
/// normalised and confined to the cache root (ADR-004).
/// </summary>
internal static class ModelCache
{
    /// <summary>The platform's per-user cache folder for Minmini.</summary>
    public static string DefaultRoot()
    {
        if (OperatingSystem.IsWindows())
        {
            return Path.Combine(RequireFolder(Environment.SpecialFolder.LocalApplicationData), "Minmini", "Cache");
        }

        string home = RequireFolder(Environment.SpecialFolder.UserProfile);
        if (OperatingSystem.IsMacOS())
        {
            return Path.Combine(home, "Library", "Caches", "Minmini");
        }

        // The XDG base directory rule: a relative XDG_CACHE_HOME is invalid and ignored.
        string? xdg = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");
        return Path.Combine(xdg is not null && Path.IsPathFullyQualified(xdg) ? xdg : Path.Combine(home, ".cache"), "minmini");
    }

    /// <summary>
    /// The cached file for a manifest entry under <paramref name="root"/> (or the default root), creating its folder
    /// readable by the current user only on Unix. Throws MN5005 if the folder cannot be made or the path would leave it.
    /// </summary>
    public static string PathFor(string? root, ModelManifestEntry entry)
    {
        try
        {
            string fullRoot = Path.TrimEndingDirectorySeparator(Path.GetFullPath(root ?? DefaultRoot()));
            string folder = Path.Combine(fullRoot, "models");
            string file = Path.GetFullPath(Path.Combine(folder, entry.Sha256 + ".gguf"));
            if (!file.StartsWith(folder + Path.DirectorySeparatorChar, StringComparison.Ordinal))
            {
                throw new DownloadException(DownloadErrorCodes.Cache, "the model's cache path would leave the cache folder.");
            }

            if (OperatingSystem.IsWindows())
            {
                Directory.CreateDirectory(folder);
            }
            else
            {
                // Applies to folders it creates; an existing folder keeps its mode.
                Directory.CreateDirectory(folder, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
            }

            return file;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            throw new DownloadException(DownloadErrorCodes.Cache, $"the model cache folder could not be used: {ex.Message} Set ModelOptions.CacheDirectory to a folder you can write.", ex);
        }
    }

    private static string RequireFolder(Environment.SpecialFolder folder)
    {
        string path = Environment.GetFolderPath(folder);
        return path.Length > 0
            ? path
            : throw new DownloadException(DownloadErrorCodes.Cache, "this user has no home or local application data folder for the model cache. Set ModelOptions.CacheDirectory.");
    }
}

namespace Minmini;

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
                // The mode applies only to the last folder CreateDirectory makes, not to parents it makes on the way,
                // so the root is created first. An existing folder keeps its mode.
                const UnixFileMode OwnerOnly = UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute;
                Directory.CreateDirectory(fullRoot, OwnerOnly);
                Directory.CreateDirectory(folder, OwnerOnly);
                RequirePrivate(folder);
            }

            return file;
        }
        catch (DownloadException)
        {
            throw;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            throw new DownloadException(DownloadErrorCodes.Cache, $"the model cache folder could not be used: {ex.Message} Set ModelOptions.CacheDirectory to a folder you can write.", ex);
        }
    }

    /// <summary>
    /// P4-R3a: the <c>models</c> folder that holds the files must not be a symbolic link or writable by other users,
    /// or another local user could swap files in it. The SHA-256 check on every load would still refuse a swapped
    /// file, but the folder is refused up front with a clear reason rather than failing later. The root above it is
    /// not checked: a shared root such as <c>--cache /tmp</c> is the caller's choice (decision 45). Ownership is not
    /// checked either; .NET has no portable API for it, and a folder owned by someone else that we can write to is
    /// group- or other-writable, which is refused.
    /// </summary>
    [System.Runtime.Versioning.UnsupportedOSPlatform("windows")]
    private static void RequirePrivate(string folder)
    {
        var info = new DirectoryInfo(folder);
        if (info.LinkTarget is not null)
        {
            throw new DownloadException(DownloadErrorCodes.Cache, $"the model cache folder {folder} is a symbolic link. Replace it with a real folder, or set ModelOptions.CacheDirectory to another folder.");
        }

        const UnixFileMode SharedWrite = UnixFileMode.GroupWrite | UnixFileMode.OtherWrite;
        if ((info.UnixFileMode & SharedWrite) != 0)
        {
            throw new DownloadException(DownloadErrorCodes.Cache, $"the model cache folder {folder} can be written by other users. Make it writable by you only (chmod go-w), or set ModelOptions.CacheDirectory to another folder.");
        }
    }

    /// <summary>
    /// P4-R3b: holds the cached file's lock, so only one process (or one load in this process) downloads, replaces
    /// or deletes it at a time; others wait, then find the finished file. The lock is the operating system's exclusive
    /// open (<see cref="FileShare.None"/>; advisory <c>flock</c> on Unix), released when the stream is disposed, even
    /// if the process dies. The lock file itself is kept: deleting it while another process waits on it would let two
    /// holders in. Two opens in one process conflict exactly as two processes do (a <c>flock</c> belongs to the open
    /// file, and Windows share modes apply per handle), so the in-process tests exercise the cross-process path.
    /// Where locking is unavailable (<c>DOTNET_SYSTEM_IO_DISABLEFILELOCKING=1</c>, or a network file system whose
    /// locks are local only), loads are not serialised and may download the same model twice; integrity still holds,
    /// since each download writes its own partial file, moves it into place whole and every load checks the SHA-256
    /// (P4 top-up review I1).
    /// </summary>
    public static async Task<FileStream> LockAsync(string file, CancellationToken cancellationToken)
    {
        string lockFile = file + ".lock";
        while (true)
        {
            try
            {
                return new FileStream(lockFile, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, bufferSize: 1);
            }
            catch (IOException ex) when (IsHeldByAnother(ex))
            {
                // Another load is downloading this model; poll until it ends. 250 ms is an estimate: short against a
                // download, long enough not to spin.
                await Task.Delay(s_lockPoll, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                throw new DownloadException(DownloadErrorCodes.Cache, $"the model cache lock could not be taken: {ex.Message} Set ModelOptions.CacheDirectory to a folder you can write.", ex);
            }
        }
    }

    private static readonly TimeSpan s_lockPoll = TimeSpan.FromMilliseconds(250);

    // Only "another holder has it" is waited out; any other failure (permissions, a missing folder) is reported.
    // Windows: ERROR_SHARING_VIOLATION and ERROR_LOCK_VIOLATION. Unix: .NET reports the flock errno EWOULDBLOCK as the
    // HResult, 11 on Linux and 35 on macOS (macOS measured 19 Nov 2026; Linux x64 and ARM64 and Windows confirmed 27 Nov
    // 2026 by the lock-wait tests, which would get MN5005 instead of waiting if the code were wrong).
    private static bool IsHeldByAnother(IOException ex) =>
        ex.GetType() == typeof(IOException) && ex.HResult switch
        {
            unchecked((int)0x80070020) or unchecked((int)0x80070021) => OperatingSystem.IsWindows(),
            11 => OperatingSystem.IsLinux(),
            35 => OperatingSystem.IsMacOS() || OperatingSystem.IsFreeBSD(),
            _ => false,
        };

    private static string RequireFolder(Environment.SpecialFolder folder)
    {
        string path = Environment.GetFolderPath(folder);
        return path.Length > 0
            ? path
            : throw new DownloadException(DownloadErrorCodes.Cache, "this user has no home or local application data folder for the model cache. Set ModelOptions.CacheDirectory.");
    }
}

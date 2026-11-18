using System.Net;
using System.Security.Cryptography;

namespace Minmini;

/// <summary>
/// Downloads one manifest entry over HTTPS (ADR-004, decision 33). The URL comes only from the manifest; redirects are
/// followed by hand so every hop is checked; the bytes go to a temporary file in the destination folder, never beyond
/// the manifest length, hashed as they arrive, and are renamed into place only when length and SHA-256 match.
/// </summary>
/// <param name="handler">The network; tests pass a fake one.</param>
/// <param name="idleTimeout">How long one hop may take to answer, and how long the body may go without a byte.</param>
/// <param name="minimumBytesPerWindow">The least the body must deliver in each <paramref name="idleTimeout"/>-long
/// window, so a server that drips a byte at a time cannot hold a download for ever (P4-R2 M1).</param>
internal sealed class ModelDownloader(HttpMessageHandler handler, TimeSpan idleTimeout, long minimumBytesPerWindow = ModelDownloader.DefaultMinimumBytesPerWindow)
{
    /// <summary>Redirects followed before the download is refused.</summary>
    public const int MaxRedirects = 5;

    /// <summary>How long a hop may take to answer, and how long the transfer may go without receiving a byte.</summary>
    public static readonly TimeSpan DefaultIdleTimeout = TimeSpan.FromSeconds(60);

    /// <summary>
    /// The slowest transfer accepted: 1 MiB per 60-second window, about 17 KiB/s, at which the 1.19 GB model would take
    /// about 19 hours. An estimate chosen as a liveness floor, far below any working connection, not a measured figure.
    /// </summary>
    public const long DefaultMinimumBytesPerWindow = 1 << 20;

    // A .partial file not written for this long belongs to a download that died with its process (P4-R2 L6). An
    // estimate: a live download writes at least every idle timeout, so an hour is far outside any live one.
    private static readonly TimeSpan s_abandoned = TimeSpan.FromHours(1);

    private const string HubHost = "huggingface.co";
    private const int ProgressStep = 1 << 20;

    /// <summary>The handler used outside tests: it never follows redirects itself.</summary>
    public static HttpMessageHandler CreateHandler() => new SocketsHttpHandler
    {
        AllowAutoRedirect = false,
        AutomaticDecompression = DecompressionMethods.None,
        ConnectTimeout = TimeSpan.FromSeconds(30),
    };

    /// <summary>Where the manifest entry is fetched from: the hub's resolve URL at the pinned revision.</summary>
    public static Uri SourceUri(ModelManifestEntry entry)
    {
        if (entry.Repository is null || entry.Revision is null || entry.FileName is null)
        {
            throw new DownloadException(DownloadErrorCodes.UnknownModel, $"the model '{entry.Name}' has no download location in the manifest. Load it from a file.");
        }

        string repository = string.Join('/', entry.Repository.Split('/').Select(Uri.EscapeDataString));
        return new Uri($"https://{HubHost}/{repository}/resolve/{Uri.EscapeDataString(entry.Revision)}/{Uri.EscapeDataString(entry.FileName)}");
    }

    /// <summary>Whether a download may connect to this address: HTTPS on the default port to the hub's domains.</summary>
    public static bool IsAllowed(Uri uri)
    {
        if (!uri.IsAbsoluteUri || uri.Scheme != Uri.UriSchemeHttps || !uri.IsDefaultPort || uri.UserInfo.Length > 0)
        {
            return false;
        }

        string host = uri.IdnHost;
        return host.Equals(HubHost, StringComparison.OrdinalIgnoreCase)
            || host.EndsWith(".huggingface.co", StringComparison.OrdinalIgnoreCase)
            || host.EndsWith(".hf.co", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Downloads <paramref name="entry"/> to <paramref name="destination"/>. Throws MN5002, MN5003, MN5004 or MN5005;
    /// on any failure, including cancellation, nothing is left at the destination or beside it.
    /// </summary>
    public async Task DownloadAsync(ModelManifestEntry entry, string destination, IProgress<ModelDownloadProgress>? progress, CancellationToken cancellationToken)
    {
        DeleteAbandoned(destination);
        using var client = new HttpClient(handler, disposeHandler: false) { Timeout = Timeout.InfiniteTimeSpan };
        (HttpResponseMessage response, string host) = await OpenAsync(client, SourceUri(entry), cancellationToken).ConfigureAwait(false);
        using HttpResponseMessage _ = response;
        if (response.Content.Headers.ContentLength is long declared && declared != entry.Length)
        {
            throw Mismatch($"{host} offers {declared} bytes, but the model is {entry.Length} bytes", written: false);
        }

        string temporary = $"{destination}.{Guid.NewGuid():N}.partial";
        try
        {
            string sha256 = await ReceiveAsync(response, host, entry.Length, temporary, progress, cancellationToken).ConfigureAwait(false);
            if (!string.Equals(sha256, entry.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                throw Mismatch($"the bytes from {host} have a different SHA-256 from the manifest's");
            }

            File.Move(temporary, destination, overwrite: true);
        }
        catch (Exception ex)
        {
            TryDelete(temporary);
            if (ex is IOException or UnauthorizedAccessException)
            {
                throw new DownloadException(DownloadErrorCodes.Cache, $"the model could not be written to the cache: {ex.Message} Check the free space, or set ModelOptions.CacheDirectory.", ex);
            }

            throw;
        }
    }

    // Sends the request and follows redirects, checking every address before connecting to it. Each hop must answer
    // within the idle timeout, which also covers a connection that never opens (P4-R1 M2, M3).
    private async Task<(HttpResponseMessage Response, string Host)> OpenAsync(HttpClient client, Uri uri, CancellationToken cancellationToken)
    {
        for (int redirects = 0; ; redirects++)
        {
            if (!IsAllowed(uri))
            {
                throw new DownloadException(
                    DownloadErrorCodes.RefusedLocation,
                    $"the download was sent to {Describe(uri)}, which is not HTTPS to the model hub (huggingface.co, *.huggingface.co, *.hf.co). Nothing was downloaded from it.");
            }

            HttpResponseMessage response;
            using var answer = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            answer.CancelAfter(idleTimeout);
            try
            {
                using var request = new HttpRequestMessage(HttpMethod.Get, uri);
                response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, answer.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException ex) when (!cancellationToken.IsCancellationRequested)
            {
                // The handler's own connect timeout surfaces as a cancellation too; neither was the caller's.
                throw new DownloadException(DownloadErrorCodes.Transfer, $"{uri.IdnHost} did not answer within {idleTimeout.TotalSeconds:0} seconds. Check the network or proxy, or load the model from a file.", ex);
            }
            catch (HttpRequestException ex)
            {
                // The handler's message is left out: hub addresses carry signed query strings (P4-R2 I3).
                throw new DownloadException(DownloadErrorCodes.Transfer, $"could not reach {uri.IdnHost}. Check the network or proxy, or load the model from a file.", ex);
            }

            int status = (int)response.StatusCode;
            if (status is 301 or 302 or 303 or 307 or 308)
            {
                Uri? location = response.Headers.Location;
                response.Dispose();
                if (location is null)
                {
                    throw new DownloadException(DownloadErrorCodes.Transfer, $"{uri.IdnHost} answered HTTP {status} without saying where to go.");
                }

                if (redirects == MaxRedirects)
                {
                    throw new DownloadException(DownloadErrorCodes.RefusedLocation, $"the download was redirected more than {MaxRedirects} times. Nothing was downloaded.");
                }

                uri = location.IsAbsoluteUri ? location : new Uri(uri, location);
                continue;
            }

            if (!response.IsSuccessStatusCode)
            {
                response.Dispose();
                throw new DownloadException(DownloadErrorCodes.Transfer, $"{uri.IdnHost} answered HTTP {status}. Try again later, or load the model from a file.");
            }

            return (response, uri.IdnHost);
        }
    }

    // Streams the body to a new temporary file and returns its SHA-256; refuses more or fewer bytes than expected.
    private async Task<string> ReceiveAsync(HttpResponseMessage response, string host, long length, string temporary, IProgress<ModelDownloadProgress>? progress, CancellationToken cancellationToken)
    {
        using var idle = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[81_920];
        long received = 0;
        long reported = 0;
        long windowStart = System.Diagnostics.Stopwatch.GetTimestamp();
        long windowBytes = 0;
        try
        {
            Stream body = await response.Content.ReadAsStreamAsync(idle.Token).ConfigureAwait(false);
            await using (body.ConfigureAwait(false))
            {
                var file = new FileStream(temporary, new FileStreamOptions
                {
                    Mode = FileMode.CreateNew,
                    Access = FileAccess.Write,
                    Share = FileShare.None,
                    Options = FileOptions.Asynchronous,
                });
                await using (file.ConfigureAwait(false))
                {
                    while (true)
                    {
                        idle.CancelAfter(idleTimeout);
                        int read;
                        try
                        {
                            read = await body.ReadAsync(buffer, idle.Token).ConfigureAwait(false);
                        }
                        catch (IOException ex)
                        {
                            // Network failures surface as IOException; the cache's own write errors are reported apart.
                            throw new DownloadException(DownloadErrorCodes.Transfer, $"the transfer from {host} failed. Try again.", ex);
                        }

                        if (read == 0)
                        {
                            break;
                        }

                        if (read > length - received)
                        {
                            throw Mismatch($"{host} sent more than the model's {length} bytes");
                        }

                        windowBytes += read;
                        if (System.Diagnostics.Stopwatch.GetElapsedTime(windowStart) >= idleTimeout)
                        {
                            if (windowBytes < minimumBytesPerWindow)
                            {
                                throw new DownloadException(DownloadErrorCodes.Transfer, $"{host} sent only {windowBytes} bytes in {idleTimeout.TotalSeconds:0} seconds, too slow to finish. Try again later.");
                            }

                            windowStart = System.Diagnostics.Stopwatch.GetTimestamp();
                            windowBytes = 0;
                        }

                        hash.AppendData(buffer, 0, read);
                        await file.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                        received += read;
                        if (received - reported >= ProgressStep || received == length)
                        {
                            reported = received;
                            progress?.Report(new ModelDownloadProgress(received, length));
                        }
                    }
                }
            }
        }
        catch (OperationCanceledException ex) when (!cancellationToken.IsCancellationRequested)
        {
            throw new DownloadException(DownloadErrorCodes.Transfer, $"{host} sent nothing for {idleTimeout.TotalSeconds:0} seconds. Try again later.", ex);
        }
        catch (HttpRequestException ex)
        {
            throw new DownloadException(DownloadErrorCodes.Transfer, $"the transfer from {host} failed. Try again.", ex);
        }

        if (received != length)
        {
            throw Mismatch($"{host} sent {received} of the model's {length} bytes");
        }

        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    // P4-R1 n7: "deleted" only when something was written; a size refused up front never reached the disk.
    private static DownloadException Mismatch(string what, bool written = true) =>
        new(DownloadErrorCodes.Checksum, $"{what}, so it is not the file the manifest names. {(written ? "It was deleted; try" : "Nothing was saved; try")} again.");

    // Host and scheme only: hub CDN addresses carry signed query strings that do not belong in messages or logs.
    private static string Describe(Uri uri) => uri.IsAbsoluteUri ? $"{uri.Scheme}://{uri.IdnHost}{(uri.IsDefaultPort ? "" : $":{uri.Port}")}" : "a relative address";

    // Removes this model's temporary files left by downloads whose process died, so they cannot fill the disk.
    private static void DeleteAbandoned(string destination)
    {
        string? folder = Path.GetDirectoryName(destination);
        if (folder is null || !Directory.Exists(folder))
        {
            return;
        }

        foreach (string partial in Directory.EnumerateFiles(folder, Path.GetFileName(destination) + ".*.partial"))
        {
            if (DateTime.UtcNow - File.GetLastWriteTimeUtc(partial) > s_abandoned)
            {
                TryDelete(partial);
            }
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Best effort: the name is random and ends in .partial, so a left-over never passes as a model.
        }
    }
}

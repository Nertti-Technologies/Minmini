using System.Net;
using System.Security.Cryptography;
using Minmini.Testing;
using Minmini.Tokenizer;
using Xunit;

namespace Minmini.Core.Tests;

/// <summary>P4-T01: hub downloads, the cache and the offline path (ADR-004, decision 33), against a fake network.</summary>
public sealed class ModelDownloadTests : IDisposable
{
    private const string Origin = "https://huggingface.co/test/tiny/resolve/0123abc/tiny.gguf";
    private const string Cdn = "https://us.aws.cdn.hf.co/xet-bridge-us/tiny?X-Amz-Signature=secret-signature";

    private readonly string _cache = Path.Combine(Path.GetTempPath(), $"minmini-cache-{Guid.NewGuid():N}");
    private readonly byte[] _bytes = GgufBuilder.TinyChatModel().Build();
    private readonly ModelManifest _manifest;
    private readonly string _cached;

    public ModelDownloadTests()
    {
        string sha256 = Convert.ToHexStringLower(SHA256.HashData(_bytes));
        _manifest = new ModelManifest([new("Tiny test model", sha256, PreTokenizer.Llama3, ChatFormat.BitNetB158, _bytes.Length, "test/tiny", "0123abc", "tiny.gguf")]);
        _cached = Path.Combine(_cache, "models", sha256 + ".gguf");
    }

    public void Dispose()
    {
        if (Directory.Exists(_cache))
        {
            Directory.Delete(_cache, recursive: true);
        }
    }

    // The tests' own cache folders are made owner-only, as Minmini makes its own: created with the process umask
    // instead, they are group-writable where the umask is 002 (common on Linux desktops), and the folder guard
    // (decision 45) rightly refuses them.
    private void CreateCacheFolders()
    {
        string models = Path.GetDirectoryName(_cached)!;
        if (OperatingSystem.IsWindows())
        {
            Directory.CreateDirectory(models);
            return;
        }

        const UnixFileMode OwnerOnly = UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute;
        Directory.CreateDirectory(_cache, OwnerOnly);
        Directory.CreateDirectory(models, OwnerOnly);
    }

    private ModelOptions Options(IProgress<ModelDownloadProgress>? progress = null, int? contextTokens = null) =>
        new() { CacheDirectory = _cache, DownloadProgress = progress, ContextTokens = contextTokens };

    private Task<TernaryModel> Load(FakeNetwork network, ModelOptions? options = null, string repository = "test/tiny", TimeSpan? idle = null, CancellationToken? cancellationToken = null) =>
        TernaryModel.LoadAsync(
            ModelSource.FromHub(repository), options ?? Options(), _manifest, () => network, idle ?? TimeSpan.FromSeconds(30), cancellationToken ?? TestContext.Current.CancellationToken);

    private static HttpResponseMessage Redirect(string to, HttpStatusCode status = HttpStatusCode.Found) =>
        new(status) { Headers = { Location = new Uri(to, UriKind.RelativeOrAbsolute) } };

    private static HttpResponseMessage Body(byte[] bytes) => new(HttpStatusCode.OK) { Content = new ByteArrayContent(bytes) };

    private async Task<DownloadException> Fails(string code, FakeNetwork network, ModelOptions? options = null, string repository = "test/tiny")
    {
        DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() => Load(network, options, repository));
        Assert.Equal(code, ex.Code);
        Assert.DoesNotContain("secret-signature", ex.Message, StringComparison.Ordinal);
        Assert.False(File.Exists(_cached));
        Assert.Empty(CacheFiles());
        return ex;
    }

    // Files in the cache other than the per-model lock files, which are kept on purpose (P4-R3b).
    private string[] CacheFiles() =>
        Directory.Exists(_cache) ? [.. Directory.GetFiles(_cache, "*", SearchOption.AllDirectories).Where(f => !f.EndsWith(".lock", StringComparison.Ordinal))] : [];

    [Fact]
    public async Task A_hub_model_downloads_through_the_cdn_redirect_into_the_cache_and_loads()
    {
        var network = new FakeNetwork(request => request.RequestUri!.AbsoluteUri == Origin ? Redirect(Cdn) : Body(_bytes));
        var reports = new List<ModelDownloadProgress>();
        using TernaryModel model = await Load(network, Options(new SynchronousProgress(reports)));

        Assert.Equal("Tiny test model", model.Info.Name);
        Assert.Equal([Origin, Cdn], network.Requests);
        Assert.Equal(_bytes, await File.ReadAllBytesAsync(_cached, TestContext.Current.CancellationToken));
        Assert.Equal([_cached], CacheFiles());
        Assert.Equal(new ModelDownloadProgress(_bytes.Length, _bytes.Length), reports[^1]);
    }

    [Fact]
    public async Task A_cached_model_loads_without_the_network()
    {
        CreateCacheFolders();
        await File.WriteAllBytesAsync(_cached, _bytes, TestContext.Current.CancellationToken);
        var network = new FakeNetwork(_ => throw new InvalidOperationException("the network must not be used"));
        using TernaryModel model = await Load(network);
        Assert.Empty(network.Requests);
    }

    [Fact]
    public async Task A_file_source_never_uses_the_network()
    {
        string path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
        await File.WriteAllBytesAsync(path, _bytes, TestContext.Current.CancellationToken);
        try
        {
            var network = new FakeNetwork(_ => throw new InvalidOperationException("the network must not be used"));
            using TernaryModel model = await TernaryModel.LoadAsync(ModelSource.FromFile(path), null, _manifest, () => network, TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken);
            Assert.Empty(network.Requests);
            Assert.False(Directory.Exists(_cache));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task A_damaged_cached_copy_is_deleted_and_reported()
    {
        CreateCacheFolders();
        byte[] damaged = (byte[])_bytes.Clone();
        damaged[^1] ^= 0x01;
        await File.WriteAllBytesAsync(_cached, damaged, TestContext.Current.CancellationToken);
        await Fails(DownloadErrorCodes.Checksum, new FakeNetwork(_ => throw new InvalidOperationException("the network must not be used")));
    }

    // P4-R1 M1: a cached copy damaged so far that it no longer parses is deleted too, so the next load downloads it.
    [Theory]
    [InlineData("truncated")]
    [InlineData("empty")]
    [InlineData("bad magic")]
    public async Task A_cached_copy_that_no_longer_parses_is_deleted_and_downloaded_again(string damage)
    {
        CreateCacheFolders();
        byte[] damaged = damage switch
        {
            "truncated" => _bytes[..(_bytes.Length / 2)],
            "empty" => [],
            _ => [(byte)(_bytes[0] ^ 0xFF), .. _bytes[1..]],
        };
        await File.WriteAllBytesAsync(_cached, damaged, TestContext.Current.CancellationToken);
        DownloadException ex = await Fails(DownloadErrorCodes.Checksum, new FakeNetwork(_ => throw new InvalidOperationException("the network must not be used")));
        Assert.IsType<ModelFileException>(ex.InnerException);

        using TernaryModel model = await Load(new FakeNetwork(_ => Body(_bytes)));
        Assert.Equal(_bytes, await File.ReadAllBytesAsync(_cached, TestContext.Current.CancellationToken));
    }

    // P4-R1 M2: a server that accepts the request and never answers is a timed-out transfer, not a hang.
    [Fact]
    public async Task A_server_that_never_answers_is_mn5003_after_the_idle_timeout()
    {
        using var network = new SilentNetwork();
        DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() =>
            TernaryModel.LoadAsync(ModelSource.FromHub("test/tiny"), Options(), _manifest, () => network, TimeSpan.FromMilliseconds(200), CancellationToken.None));
        Assert.Equal(DownloadErrorCodes.Transfer, ex.Code);
        Assert.Contains("did not answer", ex.Message, StringComparison.Ordinal);
    }

    // P4-R1 M3: the handler's own connect timeout is a coded transfer error, not a cancellation the caller never asked for.
    [Fact]
    public async Task A_connection_that_never_opens_is_mn5003()
    {
        var handler = new SocketsHttpHandler
        {
            AllowAutoRedirect = false,
            ConnectTimeout = TimeSpan.FromMilliseconds(200),
            ConnectCallback = async (_, c) =>
            {
                // Never connects, and opens no socket.
                await Task.Delay(Timeout.Infinite, c);
                throw new InvalidOperationException("unreachable");
            },
        };
        DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() =>
            TernaryModel.LoadAsync(ModelSource.FromHub("test/tiny"), Options(), _manifest, () => handler, TimeSpan.FromSeconds(30), CancellationToken.None));
        Assert.Equal(DownloadErrorCodes.Transfer, ex.Code);
    }

    // P4-R2 M1: a body that keeps arriving just inside the idle limit, but too slowly to ever finish, is refused. One
    // byte every 20 ms against a 1 s limit: about 50 bytes a window, far below 1,024, and a 20 ms wait would have to
    // stretch 50 times to trip the idle check instead (it once did against 150 ms on a loaded machine, PB top-up gate).
    [Fact]
    public async Task A_body_that_drips_too_slowly_is_mn5003()
    {
        ModelManifestEntry entry = _manifest.FindRepository("test/tiny")!;
        string destination = ModelCache.PathFor(_cache, entry);
        var network = new FakeNetwork(_ => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StreamContent(new UnseekableStream(_bytes, dripMilliseconds: 20)) });
        var downloader = new ModelDownloader(network, TimeSpan.FromSeconds(1), minimumBytesPerWindow: 1024);
        DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() => downloader.DownloadAsync(entry, destination, null, TestContext.Current.CancellationToken));
        Assert.Equal(DownloadErrorCodes.Transfer, ex.Code);
        Assert.Contains("too slow", ex.Message, StringComparison.Ordinal);
        Assert.Empty(Directory.GetFiles(Path.GetDirectoryName(destination)!));
    }

    // P4-R2 L6: temporary files left by a process that died are removed; one still being written is not.
    [Fact]
    public async Task Abandoned_partial_files_are_removed_before_a_download()
    {
        CreateCacheFolders();
        string abandoned = $"{_cached}.{Guid.NewGuid():N}.partial";
        string live = $"{_cached}.{Guid.NewGuid():N}.partial";
        await File.WriteAllBytesAsync(abandoned, [1, 2, 3], TestContext.Current.CancellationToken);
        await File.WriteAllBytesAsync(live, [1, 2, 3], TestContext.Current.CancellationToken);
        File.SetLastWriteTimeUtc(abandoned, DateTime.UtcNow.AddHours(-2));

        using TernaryModel model = await Load(new FakeNetwork(_ => Body(_bytes)));
        Assert.False(File.Exists(abandoned));
        Assert.True(File.Exists(live));
    }

    [Fact]
    public async Task An_unknown_repository_is_mn5001_without_the_network()
    {
        var network = new FakeNetwork(_ => throw new InvalidOperationException("the network must not be used"));
        await Fails(DownloadErrorCodes.UnknownModel, network, repository: "someone/other-model");
        Assert.Empty(network.Requests);
    }

    // P4 top-up review L1: repository text quoted in a message cannot break or reverse a log line.
    [Theory]
    [InlineData("a/b\nfake log line", "a/b?fake log line")]
    [InlineData("a/b\u2028fake", "a/b?fake")]
    [InlineData("a/b\u2029fake", "a/b?fake")]
    [InlineData("a/\u202Eb", "a/?b")]
    [InlineData("a/\u200Bb", "a/?b")]
    public void Quoted_repository_text_is_made_safe(string text, string shown) =>
        Assert.Equal(shown, TernaryModel.Printable(text));

    // Built at run time: attribute strings are stored as UTF-8, which cannot hold a lone surrogate.
    [Fact]
    public void Lone_surrogates_are_replaced_and_pairs_kept()
    {
        Assert.Equal("a/?b", TernaryModel.Printable("a/" + '\uD800' + "b"));
        Assert.Equal("a/b?", TernaryModel.Printable("a/b" + '\uDC00'));
        Assert.Equal("a/??b", TernaryModel.Printable("a/" + '\uDC00' + '\uD800' + "b"));
        Assert.Equal("a/\uD83D\uDE00", TernaryModel.Printable("a/\uD83D\uDE00"));

        // A format character outside the basic plane (a tag character, two UTF-16 units) is one replaced character.
        Assert.Equal("a/?b", TernaryModel.Printable("a/\U000E0041b"));
    }

    [Fact]
    public void Quoted_text_is_cut_without_splitting_a_surrogate_pair()
    {
        string text = new string('x', 95) + "\uD83D\uDE00" + "tail";
        Assert.Equal(new string('x', 95) + "…", TernaryModel.Printable(text));
        Assert.Equal(new string('x', 96) + "…", TernaryModel.Printable(new string('x', 100)));
        Assert.Equal(new string('x', 96), TernaryModel.Printable(new string('x', 96)));
    }

    [Fact]
    public async Task An_unknown_repository_message_carries_no_line_break_or_bidi_override()
    {
        DownloadException ex = await Fails(DownloadErrorCodes.UnknownModel, new FakeNetwork(_ => throw new InvalidOperationException("the network must not be used")), repository: "someone/x\u2028injected\u202E");
        Assert.Contains("'someone/x?injected?'", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Options_are_checked_before_downloading()
    {
        var network = new FakeNetwork(_ => throw new InvalidOperationException("the network must not be used"));
        GenerationException ex = await Assert.ThrowsAsync<GenerationException>(() => Load(network, Options(contextTokens: 1)));
        Assert.Equal(GenerationErrorCodes.InvalidOptions, ex.Code);
        Assert.Empty(network.Requests);
    }

    [Theory]
    [InlineData("https://evil.example/tiny")]
    [InlineData("https://evilhf.co/tiny")]
    [InlineData("https://hf.co.evil.example/tiny")]
    [InlineData("https://huggingface.co.evil.example/tiny")]
    [InlineData("http://us.aws.cdn.hf.co/tiny")]
    [InlineData("https://us.aws.cdn.hf.co:8443/tiny")]
    [InlineData("https://user:password@us.aws.cdn.hf.co/tiny")]
    [InlineData("ftp://us.aws.cdn.hf.co/tiny")]
    public async Task A_redirect_off_the_hub_is_refused_before_connecting(string location)
    {
        var network = new FakeNetwork(request => request.RequestUri!.AbsoluteUri == Origin ? Redirect(location) : Body(_bytes));
        DownloadException ex = await Fails(DownloadErrorCodes.RefusedLocation, network);
        Assert.Equal([Origin], network.Requests);
        Assert.DoesNotContain("password", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_relative_redirect_stays_on_the_hub()
    {
        var network = new FakeNetwork(request => request.RequestUri!.AbsoluteUri == Origin ? Redirect("/api/tiny", HttpStatusCode.TemporaryRedirect) : Body(_bytes));
        using TernaryModel model = await Load(network);
        Assert.Equal("https://huggingface.co/api/tiny", network.Requests[1]);
    }

    [Theory]
    [InlineData(5, true)]
    [InlineData(6, false)]
    public async Task At_most_five_redirects_are_followed(int redirects, bool loads)
    {
        var network = new FakeNetwork(request =>
        {
            int hop = request.RequestUri!.AbsoluteUri == Origin ? 0 : int.Parse(request.RequestUri.Segments[^1], System.Globalization.CultureInfo.InvariantCulture);
            return hop < redirects ? Redirect($"https://cdn.hf.co/{hop + 1}") : Body(_bytes);
        });

        if (loads)
        {
            using TernaryModel model = await Load(network);
        }
        else
        {
            await Fails(DownloadErrorCodes.RefusedLocation, network);
        }
    }

    [Fact]
    public async Task Bytes_with_another_hash_are_mn5004_and_deleted()
    {
        byte[] other = (byte[])_bytes.Clone();
        other[100] ^= 0x01;
        DownloadException ex = await Fails(DownloadErrorCodes.Checksum, new FakeNetwork(_ => Body(other)));
        Assert.Contains("It was deleted", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_declared_length_other_than_the_manifests_is_mn5004()
    {
        DownloadException ex = await Fails(DownloadErrorCodes.Checksum, new FakeNetwork(_ => Body([.. _bytes, 0])));

        // P4-R1 n7: refused before anything was written, so the message does not claim a deletion.
        Assert.Contains("Nothing was saved", ex.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(-1)]
    public async Task A_body_longer_or_shorter_than_the_model_is_mn5004(int extra)
    {
        // No Content-Length, so only the bytes themselves can tell.
        byte[] body = extra > 0 ? [.. _bytes, 0] : _bytes[..^1];
        await Fails(DownloadErrorCodes.Checksum, new FakeNetwork(_ => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StreamContent(new UnseekableStream(body)) }));
    }

    [Fact]
    public async Task An_error_status_is_mn5003()
    {
        DownloadException ex = await Fails(DownloadErrorCodes.Transfer, new FakeNetwork(_ => new HttpResponseMessage(HttpStatusCode.NotFound)));
        Assert.Contains("404", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_redirect_without_a_location_is_mn5003()
    {
        await Fails(DownloadErrorCodes.Transfer, new FakeNetwork(_ => new HttpResponseMessage(HttpStatusCode.Found)));
    }

    [Fact]
    public async Task A_connection_failure_is_mn5003()
    {
        await Fails(DownloadErrorCodes.Transfer, new FakeNetwork(_ => throw new HttpRequestException("connection refused")));
    }

    [Fact]
    public async Task A_failure_mid_transfer_is_mn5003()
    {
        await Fails(DownloadErrorCodes.Transfer, new FakeNetwork(_ => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StreamContent(new UnseekableStream(_bytes, failAfter: 1000)) }));
    }

    [Fact]
    public async Task A_stalled_transfer_is_mn5003()
    {
        var network = new FakeNetwork(_ => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StreamContent(new UnseekableStream(_bytes, stallAfter: 1000)) });
        DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() => Load(network, idle: TimeSpan.FromMilliseconds(200)));
        Assert.Equal(DownloadErrorCodes.Transfer, ex.Code);
        Assert.Empty(CacheFiles());
    }

    [Fact]
    public async Task Cancelling_mid_transfer_leaves_nothing_behind()
    {
        using var cancel = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        var network = new FakeNetwork(_ => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StreamContent(new UnseekableStream(_bytes, stallAfter: 1000, onStall: cancel.Cancel)) });
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Load(network, cancellationToken: cancel.Token));
        Assert.Empty(CacheFiles());
    }

    [Fact]
    public async Task A_cache_folder_that_cannot_be_made_is_mn5005()
    {
        // A file where the cache folder should be.
        string blocked = _cache + ".file";
        await File.WriteAllBytesAsync(blocked, [1], TestContext.Current.CancellationToken);
        try
        {
            DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() => Load(new FakeNetwork(_ => Body(_bytes)), new ModelOptions { CacheDirectory = blocked }));
            Assert.Equal(DownloadErrorCodes.Cache, ex.Code);
        }
        finally
        {
            File.Delete(blocked);
        }
    }

    [Fact]
    public void The_official_model_is_fetched_from_its_pinned_revision()
    {
        ModelManifestEntry entry = ModelManifest.Shipped.FindRepository("microsoft/bitnet-b1.58-2B-4T-gguf")!;
        Assert.Equal(
            "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/a1f2f1c765812aa8af3f6eda4a313707064bba15/ggml-model-i2_s.gguf",
            ModelDownloader.SourceUri(entry).AbsoluteUri);
    }

    [Fact]
    public void The_real_handler_never_follows_redirects_itself()
    {
        using HttpMessageHandler handler = ModelDownloader.CreateHandler();
        Assert.False(Assert.IsType<SocketsHttpHandler>(handler).AllowAutoRedirect);
    }

    [Fact]
    public void The_default_cache_is_a_per_user_folder()
    {
        string root = ModelCache.DefaultRoot();
        Assert.True(Path.IsPathFullyQualified(root));
        Assert.EndsWith(OperatingSystem.IsWindows() || OperatingSystem.IsMacOS() ? "Minmini" + (OperatingSystem.IsWindows() ? Path.DirectorySeparatorChar + "Cache" : "") : "minmini", root, StringComparison.Ordinal);
    }

    // Found on the macOS clean-machine test: a cache root Minmini created was left readable by other users.
    [Fact]
    public void Cache_folders_minmini_creates_are_owner_only_on_unix()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Unix file modes only.");
            return;
        }

        string root = Path.Combine(_cache, "new", "root");
        ModelCache.PathFor(root, ModelManifest.Shipped.FindRepository("microsoft/bitnet-b1.58-2B-4T-gguf")!);
        const UnixFileMode OwnerOnly = UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute;
        Assert.Equal(OwnerOnly, File.GetUnixFileMode(root));
        Assert.Equal(OwnerOnly, File.GetUnixFileMode(Path.Combine(root, "models")));
    }

    // P4-R3a (decision 45): the folder holding the files must not be writable by others or a symbolic link.
    [Theory]
    [InlineData("group-writable")]
    [InlineData("other-writable")]
    [InlineData("symlink")]
    public async Task An_unsafe_models_folder_is_refused_on_unix(string kind)
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Unix file modes and links only.");
            return;
        }

        string models = Path.Combine(_cache, "models");
        const UnixFileMode Owner = UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute;
        if (kind == "symlink")
        {
            string elsewhere = Path.Combine(_cache, "elsewhere");
            Directory.CreateDirectory(elsewhere, Owner);
            Directory.CreateSymbolicLink(models, elsewhere);
        }
        else
        {
            Directory.CreateDirectory(models, Owner);
            File.SetUnixFileMode(models, Owner | (kind == "group-writable" ? UnixFileMode.GroupWrite : UnixFileMode.OtherWrite));
        }

        var network = new FakeNetwork(_ => throw new InvalidOperationException("the network must not be used"));
        DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() => Load(network));
        Assert.Equal(DownloadErrorCodes.Cache, ex.Code);
        Assert.Contains(kind == "symlink" ? "symbolic link" : "written by other users", ex.Message, StringComparison.Ordinal);
        Assert.Empty(network.Requests);
    }

    // A shared root, such as /tmp, is the caller's choice; only the models folder inside it must be private.
    [Fact]
    public async Task A_shared_root_with_a_private_models_folder_is_accepted()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Unix file modes only.");
            return;
        }

        Directory.CreateDirectory(_cache);
        File.SetUnixFileMode(_cache, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute | UnixFileMode.OtherRead | UnixFileMode.OtherWrite | UnixFileMode.OtherExecute);
        using TernaryModel model = await Load(new FakeNetwork(_ => Body(_bytes)));
        Assert.Equal("Tiny test model", model.Info.Name);
    }

    // P4-R3b (decision 46): a second load of the same model waits for the first one's download, then uses its file.
    [Fact]
    public async Task Concurrent_loads_of_one_model_download_it_once()
    {
        using var release = new ManualResetEventSlim();
        int requests = 0;
        var network = new FakeNetwork(_ =>
        {
            Interlocked.Increment(ref requests);
            release.Wait(TestContext.Current.CancellationToken);
            return Body(_bytes);
        });

        Task<TernaryModel> first = Task.Run(() => Load(network), TestContext.Current.CancellationToken);
        while (Volatile.Read(ref requests) == 0)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Task<TernaryModel> second = Task.Run(() => Load(network), TestContext.Current.CancellationToken);
        await Task.Delay(600, TestContext.Current.CancellationToken);
        Assert.False(second.IsCompleted);

        release.Set();
        using TernaryModel a = await first;
        using TernaryModel b = await second;
        Assert.Equal(1, requests);
        Assert.Equal([_cached], CacheFiles());
    }

    [Fact]
    public async Task A_load_waiting_for_the_lock_can_be_cancelled()
    {
        string file = ModelCache.PathFor(_cache, _manifest.FindRepository("test/tiny")!);
        using FileStream held = await ModelCache.LockAsync(file, TestContext.Current.CancellationToken);
        using var cancel = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        cancel.CancelAfter(300);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Load(new FakeNetwork(_ => Body(_bytes)), cancellationToken: cancel.Token));
        Assert.False(File.Exists(_cached));
    }

    // P4 top-up review m1: a load that finds a damaged copy waits for the lock, during which another load replaces
    // the copy with a fresh download. The fresh copy is kept and loaded, not deleted.
    [Fact]
    public async Task A_damaged_copy_replaced_while_waiting_for_the_lock_is_kept_and_loaded()
    {
        CreateCacheFolders();
        byte[] damaged = (byte[])_bytes.Clone();
        damaged[^1] ^= 0x01;
        await File.WriteAllBytesAsync(_cached, damaged, TestContext.Current.CancellationToken);
        Task<TernaryModel> load;
        using (FileStream held = await ModelCache.LockAsync(_cached, TestContext.Current.CancellationToken))
        {
            var opening = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            load = Task.Run(() => LoadSignalling(opening), TestContext.Current.CancellationToken);

            // The load has stamped the damaged copy and is opening it; the tiny model fails its check in milliseconds,
            // so still running after this, it is waiting for the lock.
            await opening.Task.WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken);
            await Task.Delay(500, TestContext.Current.CancellationToken);
            Assert.False(load.IsCompleted);

            // Replaced as a download does it: a new file moved into place.
            string fresh = _cached + ".fresh";
            await File.WriteAllBytesAsync(fresh, _bytes, TestContext.Current.CancellationToken);
            File.SetLastWriteTimeUtc(fresh, File.GetLastWriteTimeUtc(_cached).AddSeconds(5));
            File.Move(fresh, _cached, overwrite: true);
        }

        using TernaryModel model = await load.WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken);
        Assert.Equal(_bytes, await File.ReadAllBytesAsync(_cached, TestContext.Current.CancellationToken));
    }

    // P4 top-up review m1: the wait for the lock before deleting a damaged copy is cancellable, and leaves the file.
    [Fact]
    public async Task A_damaged_copy_load_waiting_for_the_lock_can_be_cancelled()
    {
        CreateCacheFolders();
        byte[] damaged = (byte[])_bytes.Clone();
        damaged[^1] ^= 0x01;
        await File.WriteAllBytesAsync(_cached, damaged, TestContext.Current.CancellationToken);
        using FileStream held = await ModelCache.LockAsync(_cached, TestContext.Current.CancellationToken);
        using var cancel = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        var opening = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Task<TernaryModel> load = LoadSignalling(opening, cancel.Token);

        // Cancelled only once the load has opened the damaged copy and gone on to wait for the lock.
        await opening.Task.WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken);
        await Task.Delay(500, TestContext.Current.CancellationToken);
        Assert.False(load.IsCompleted);
        await cancel.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => load.WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken));
        Assert.Equal(damaged, await File.ReadAllBytesAsync(_cached, TestContext.Current.CancellationToken));
    }

    // A cached-model load with no network that signals just before it opens the cached file.
    private Task<TernaryModel> LoadSignalling(TaskCompletionSource opening, CancellationToken? cancellationToken = null) =>
        TernaryModel.LoadAsync(
            ModelSource.FromHub("test/tiny"), Options(), _manifest, () => new FakeNetwork(_ => throw new InvalidOperationException("the network must not be used")),
            TimeSpan.FromSeconds(30), cancellationToken ?? TestContext.Current.CancellationToken, beforeOpen: () => opening.TrySetResult());

    // P4 top-up review m2: the cached file is deleted (by another load, finding it damaged) between the check that it
    // exists and the open. The load downloads it afresh instead of failing with MN1009.
    [Fact]
    public async Task A_cached_copy_deleted_just_before_it_is_opened_is_downloaded_again()
    {
        CreateCacheFolders();
        await File.WriteAllBytesAsync(_cached, _bytes, TestContext.Current.CancellationToken);
        var network = new FakeNetwork(_ => Body(_bytes));
        bool deleted = false;
        using TernaryModel model = await TernaryModel.LoadAsync(
            ModelSource.FromHub("test/tiny"), Options(), _manifest, () => network, TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken,
            beforeOpen: () =>
            {
                if (!deleted)
                {
                    deleted = true;
                    File.Delete(_cached);
                }
            });

        Assert.Single(network.Requests);
        Assert.Equal(_bytes, await File.ReadAllBytesAsync(_cached, TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task The_lock_is_free_again_once_released()
    {
        string file = Path.Combine(_cache, "x.gguf");
        Directory.CreateDirectory(_cache);
        using (await ModelCache.LockAsync(file, TestContext.Current.CancellationToken))
        {
        }

        using FileStream again = await ModelCache.LockAsync(file, TestContext.Current.CancellationToken).WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken);
        Assert.True(File.Exists(file + ".lock"));
    }

    [Fact]
    public async Task A_lock_that_cannot_be_created_is_mn5005_not_a_wait()
    {
        string file = Path.Combine(_cache, "missing-folder", "x.gguf");
        DownloadException ex = await Assert.ThrowsAsync<DownloadException>(() => ModelCache.LockAsync(file, TestContext.Current.CancellationToken).WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken));
        Assert.Equal(DownloadErrorCodes.Cache, ex.Code);
    }

    [Fact]
    public void A_source_prints_no_local_path()
    {
        Assert.DoesNotContain("secret", ModelSource.FromFile("/home/secret/model.gguf").ToString(), StringComparison.Ordinal);
        Assert.Contains("test/tiny", ModelSource.FromHub("test/tiny").ToString(), StringComparison.Ordinal);
    }

    // Answers each request from a function and records the addresses asked for, in order.
    private sealed class FakeNetwork(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        public List<string> Requests { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requests.Add(request.RequestUri!.AbsoluteUri);
            return Task.FromResult(respond(request));
        }
    }

    // Progress<T> posts to the thread pool; this one records on the reporting thread, so the list is complete on return.
    // Accepts every request and never answers it.
    private sealed class SilentNetwork : HttpMessageHandler
    {
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            await Task.Delay(Timeout.Infinite, cancellationToken);
            throw new InvalidOperationException("unreachable");
        }
    }

    private sealed class SynchronousProgress(List<ModelDownloadProgress> reports) : IProgress<ModelDownloadProgress>
    {
        public void Report(ModelDownloadProgress value) => reports.Add(value);
    }

    // A body of unknown length that can fail or stall part way.
    private sealed class UnseekableStream(byte[] bytes, int failAfter = -1, int stallAfter = -1, Action? onStall = null, int dripMilliseconds = 0) : Stream
    {
        private int _position;

        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => throw new NotSupportedException();

        public override long Position { get => _position; set => throw new NotSupportedException(); }

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException("asynchronous reads only");

        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            if (failAfter >= 0 && _position >= failAfter)
            {
                throw new IOException("the connection was reset");
            }

            if (stallAfter >= 0 && _position >= stallAfter)
            {
                onStall?.Invoke();
                await Task.Delay(Timeout.Infinite, cancellationToken);
            }

            // Stop at the next failure or stall point, so it is reached exactly.
            int end = bytes.Length;
            end = failAfter >= 0 ? Math.Min(end, failAfter) : end;
            end = stallAfter >= 0 ? Math.Min(end, stallAfter) : end;
            int count = Math.Min(Math.Min(buffer.Length, 4096), end - _position);
            if (dripMilliseconds > 0 && count > 0)
            {
                // One byte at a time, each just inside any idle limit: a server holding the download open.
                await Task.Delay(dripMilliseconds, cancellationToken);
                count = 1;
            }

            bytes.AsMemory(_position, count).CopyTo(buffer);
            _position += count;
            return count;
        }

        public override void Flush()
        {
        }

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}

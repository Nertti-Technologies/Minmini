using System.Security.Cryptography;
using Minmini.Testing;
using Xunit;

namespace Minmini.Gguf.Tests;

/// <summary>Decision 27: the SHA-256 is of exactly the bytes parsed and loaded, read once through one handle.</summary>
public sealed class ModelFileReaderTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
    private readonly byte[] _bytes = GgufBuilder.TinyBitNet().Build();

    public ModelFileReaderTests() => File.WriteAllBytes(_path, _bytes);

    public void Dispose() => File.Delete(_path);

    private static string ReadAll(ModelFileReader reader, Dictionary<string, byte[]>? into = null) =>
        reader.ReadTensors(
            tensor =>
            {
                byte[] buffer = new byte[tensor.ByteLength];
                into?.Add(tensor.Name, buffer);
                return buffer;
            },
            TestContext.Current.CancellationToken);

    [Fact]
    public void The_hash_is_the_files_and_the_tensors_equal_positioned_reads()
    {
        var read = new Dictionary<string, byte[]>();
        using (ModelFileReader reader = ModelFileReader.Open(_path))
        {
            Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(_bytes)), ReadAll(reader, read));
            Assert.Equal(_bytes.Length, reader.Length);
        }

        using IModelFile model = ModelFile.Open(_path);
        Assert.Equal(model.Tensors.Count, read.Count);
        foreach (TensorInfo tensor in model.Tensors)
        {
            byte[] expected = new byte[tensor.ByteLength];
            model.CopyTensor(tensor, expected);
            Assert.Equal(expected, read[tensor.Name]);
        }
    }

    [Fact]
    public void A_file_swapped_after_opening_does_not_change_what_is_read_or_hashed()
    {
        using ModelFileReader reader = ModelFileReader.Open(_path);
        string other = _path + ".other";
        File.WriteAllBytes(other, GgufBuilder.TinyBitNet(seed: 2).Build());
        if (OperatingSystem.IsWindows())
        {
            // Windows refuses to replace a file that is open, which is the protection there.
            Assert.ThrowsAny<UnauthorizedAccessException>(() => File.Move(other, _path, overwrite: true));
            File.Delete(other);
        }
        else
        {
            File.Move(other, _path, overwrite: true);
        }

        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(_bytes)), ReadAll(reader));
    }

    [Fact]
    public void Bytes_changed_in_place_during_the_read_are_the_bytes_hashed()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Windows refuses to open the file for writing while the reader holds it, which is the protection.");
        }

        using ModelFileReader reader = ModelFileReader.Open(_path);
        TensorInfo last = reader.Tensors[^1];
        byte[] changed = (byte[])_bytes.Clone();
        changed[last.FileOffset] ^= 0x01;
        using (var writer = new FileStream(_path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite))
        {
            writer.Position = last.FileOffset;
            writer.WriteByte(changed[last.FileOffset]);
        }

        // The loaded bytes include the change, so the hash must too: it is not the original file's hash.
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(changed)), ReadAll(reader));
    }

    [Fact]
    public void A_destination_of_the_wrong_size_is_refused()
    {
        using ModelFileReader reader = ModelFileReader.Open(_path);
        Assert.Throws<ArgumentException>(() => reader.ReadTensors(t => new byte[t.ByteLength + 1], TestContext.Current.CancellationToken));
    }

    [Fact]
    public void Tensors_can_be_read_once()
    {
        using ModelFileReader reader = ModelFileReader.Open(_path);
        _ = ReadAll(reader);
        Assert.Throws<InvalidOperationException>(() => ReadAll(reader));
    }

    [Fact]
    public void Reading_can_be_cancelled()
    {
        using ModelFileReader reader = ModelFileReader.Open(_path);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Assert.Throws<OperationCanceledException>(() => reader.ReadTensors(t => new byte[t.ByteLength], cancelled.Token));
    }

    [Fact]
    public void A_file_shortened_after_opening_is_mn1009()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Windows refuses to open the file for writing while the reader holds it, which is the protection.");
        }

        using ModelFileReader reader = ModelFileReader.Open(_path);
        using (var writer = new FileStream(_path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite))
        {
            writer.SetLength(reader.Tensors[^1].FileOffset + 1);
        }

        Assert.Equal(ModelFileErrorCodes.Io, Assert.Throws<ModelFileException>(() => ReadAll(reader)).Code);
    }

    [Fact]
    public async Task A_symbolic_link_to_a_named_pipe_is_refused_without_blocking()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Windows has no named pipes in the file system.");
        }

        string pipe = _path + ".pipe";
        string link = _path + ".link";
        using (var mkfifo = System.Diagnostics.Process.Start("mkfifo", pipe))
        {
            await mkfifo.WaitForExitAsync(TestContext.Current.CancellationToken);
        }

        File.CreateSymbolicLink(link, pipe);
        try
        {
            foreach (Func<object> open in (Func<object>[])[() => ModelFile.Open(link), () => ModelFileReader.Open(link)])
            {
                Task<ModelFileException> attempt = Task.Run(() => Assert.Throws<ModelFileException>(open), TestContext.Current.CancellationToken);
                Assert.Same(attempt, await Task.WhenAny(attempt, Task.Delay(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken)));
                Assert.Equal(ModelFileErrorCodes.NotGguf, (await attempt).Code);
            }
        }
        finally
        {
            File.Delete(link);
            File.Delete(pipe);
        }
    }
}

using System.Buffers.Binary;
using Minmini.Testing;
using Xunit;

namespace Minmini.Gguf.Tests;

/// <summary>Reading tensors from an open model file: short reads and non-finite float values.</summary>
public sealed class ModelFileReadTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");

    public void Dispose() => File.Delete(_path);

    private IModelFile Open(GgufBuilder builder)
    {
        File.WriteAllBytes(_path, builder.Build());
        return ModelFile.Open(_path);
    }

    private static ModelFileException Copy(IModelFile model, string name)
    {
        TensorInfo tensor = model.GetTensor(name);
        return Assert.Throws<ModelFileException>(() => model.CopyTensor(tensor, new byte[tensor.ByteLength]));
    }

    // Security review M1: a file shortened after validation gives MN1009, not a crash.
    [Fact]
    public void A_file_shortened_while_open_is_an_io_error()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Windows refuses to open the file for writing while the model holds it, which is the protection.");
        }

        using IModelFile model = Open(GgufBuilder.TinyBitNet());
        using (var writer = new FileStream(_path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite))
        {
            writer.SetLength(1_000);
        }

        ModelFileException ex = Copy(model, "output_norm.weight");
        Assert.Equal(ModelFileErrorCodes.Io, ex.Code);
        Assert.Contains("became shorter", ex.Message, StringComparison.Ordinal);
    }

    // Security review M2: non-finite float weights are rejected when read.
    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public void Non_finite_f32_value(float value)
    {
        byte[] data = new byte[128 * 4];
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(77 * 4), value);
        using IModelFile model = Open(GgufBuilder.TinyBitNet().WithTensor("blk.0.ffn_norm.weight", t => t with { Data = data }));
        Assert.Equal(ModelFileErrorCodes.TensorData, Copy(model, "blk.0.ffn_norm.weight").Code);
    }

    [Theory]
    [InlineData(0x7E00)] // NaN
    [InlineData(0x7C00)] // +infinity
    [InlineData(0xFC00)] // -infinity
    public void Non_finite_f16_value(int bits)
    {
        byte[] data = new byte[128 * 8 * 2];
        BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(1_000), (ushort)bits);
        using IModelFile model = Open(GgufBuilder.TinyBitNet().WithTensor("token_embd.weight", t => t with { Data = data }));
        Assert.Equal(ModelFileErrorCodes.TensorData, Copy(model, "token_embd.weight").Code);
    }

    [Fact]
    public void Largest_finite_values_are_accepted()
    {
        byte[] f32 = new byte[128 * 4];
        BinaryPrimitives.WriteSingleLittleEndian(f32, float.MaxValue);
        byte[] f16 = new byte[128 * 8 * 2];
        BinaryPrimitives.WriteHalfLittleEndian(f16, Half.MinValue);
        using IModelFile model = Open(GgufBuilder.TinyBitNet()
            .WithTensor("output_norm.weight", t => t with { Data = f32 })
            .WithTensor("token_embd.weight", t => t with { Data = f16 }));
        foreach (TensorInfo tensor in model.Tensors)
        {
            model.CopyTensor(tensor, new byte[tensor.ByteLength]);
        }
    }

    [Fact]
    public void Several_threads_can_read_at_once()
    {
        using IModelFile model = Open(GgufBuilder.TinyBitNet(blocks: 4));
        byte[][] first = [.. model.Tensors.Select(t => { byte[] b = new byte[t.ByteLength]; model.CopyTensor(t, b); return b; })];
        Parallel.For(0, 64, i =>
        {
            TensorInfo tensor = model.Tensors[i % model.Tensors.Count];
            byte[] copy = new byte[tensor.ByteLength];
            model.CopyTensor(tensor, copy);
            Assert.Equal(first[i % model.Tensors.Count], copy);
        });
    }
}

public sealed class SpecialFileTests
{
    [Fact]
    public async Task A_named_pipe_is_refused_without_blocking()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Windows has no named pipes in the file system.");
        }

        string path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.pipe");
        using (var mkfifo = System.Diagnostics.Process.Start("mkfifo", path))
        {
            await mkfifo.WaitForExitAsync(TestContext.Current.CancellationToken);
            Assert.Equal(0, mkfifo.ExitCode);
        }

        try
        {
            // Without the check, opening blocks until a writer appears; a test that hangs is the failure.
            Task<ModelFileException> open = Task.Run(() => Assert.Throws<ModelFileException>(() => ModelFile.Open(path)), TestContext.Current.CancellationToken);
            Task done = await Task.WhenAny(open, Task.Delay(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
            Assert.Same(open, done);
            Assert.Equal(ModelFileErrorCodes.NotGguf, (await open).Code);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void A_device_is_refused()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.Skip("Windows devices have no file-system path.");
        }

        Assert.Equal(ModelFileErrorCodes.NotGguf, Assert.Throws<ModelFileException>(() => ModelFile.Open("/dev/zero")).Code);
    }

    [Fact]
    public void A_directory_is_an_io_error() =>
        Assert.Equal(ModelFileErrorCodes.Io, Assert.Throws<ModelFileException>(() => ModelFile.Open(Path.GetTempPath())).Code);
}

public sealed class ForgedRecordTests
{
    [Fact]
    public void A_tensor_description_that_is_not_the_files_own_is_refused()
    {
        string path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, GgufBuilder.TinyBitNet().Build());
        try
        {
            using IModelFile model = ModelFile.Open(path);
            TensorInfo own = model.GetTensor("output_norm.weight");
            byte[] buffer = new byte[own.ByteLength];

            // Same name and size, pointing elsewhere in the file: a hand-built description is not trusted.
            TensorInfo forged = own with { FileOffset = own.FileOffset - 64 };
            Assert.Throws<ArgumentException>(() => model.CopyTensor(forged, buffer));
            model.CopyTensor(own with { }, buffer);
        }
        finally
        {
            File.Delete(path);
        }
    }
}

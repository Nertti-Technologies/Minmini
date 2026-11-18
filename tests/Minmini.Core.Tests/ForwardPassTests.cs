using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Testing;
using Xunit;

namespace Minmini.Core.Tests;

public sealed class ForwardPassTests
{
    private static BitNetWeights Load(GgufBuilder builder)
    {
        string path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, builder.Build());
        try
        {
            using IModelFile model = ModelFile.Open(path);
            return BitNetWeights.Load(model);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static readonly BitNetWeights s_tiny = Load(GgufBuilder.TinyBitNet(blocks: 2));

    private static float[][] Run(BitNetWeights weights, params int[] tokens)
    {
        var pass = new ForwardPass(weights, new ScalarTernaryKernel());
        return [.. tokens.Select(t => pass.Next(t).ToArray())];
    }

    [Fact]
    public void Produces_finite_logits_for_every_token()
    {
        float[][] logits = Run(s_tiny, 1, 5, 2, 7);
        Assert.All(logits, l => Assert.Equal(8, l.Length));
        Assert.All(logits.SelectMany(l => l), v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void Is_deterministic() =>
        Assert.Equal(Run(s_tiny, 3, 1, 4), Run(s_tiny, 3, 1, 4));

    [Fact]
    public void Earlier_tokens_change_later_logits() =>
        Assert.NotEqual(Run(s_tiny, 1, 4)[1], Run(s_tiny, 2, 4)[1]);

    [Fact]
    public void Matches_an_independent_double_precision_reference()
    {
        int[] tokens = [1, 5, 2, 7, 0, 3];
        float[][] actual = Run(s_tiny, tokens);
        double[][] expected = NaiveReference.Run(s_tiny, tokens);
        for (int t = 0; t < tokens.Length; t++)
        {
            double range = expected[t].Max() - expected[t].Min();
            for (int v = 0; v < expected[t].Length; v++)
            {
                // Half-precision rounding and int8 requantization differ slightly between the two; wiring errors
                // (wrong head, wrong pairing, missing norm) change logits by a large fraction of their range.
                Assert.True(Math.Abs(actual[t][v] - expected[t][v]) <= 0.05 * range, $"position {t}, token {v}: {actual[t][v]} vs {expected[t][v]}");
            }
        }
    }

    [Fact]
    public void Rejects_a_token_outside_the_vocabulary()
    {
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel());
        Assert.Throws<ArgumentOutOfRangeException>(() => pass.Next(8));
        Assert.Throws<ArgumentOutOfRangeException>(() => pass.Next(-1));
    }

    [Fact]
    public void Stops_at_the_context_length()
    {
        var pass = new ForwardPass(s_tiny, new ScalarTernaryKernel());
        for (int i = 0; i < 16; i++)
        {
            pass.Next(i % 8);
        }

        Assert.Throws<InvalidOperationException>(() => pass.Next(0));
    }

    [Fact]
    public void Invalid_ternary_code_fails_at_load()
    {
        byte[] bad = new byte[(128 * 128 / 4) + 32];
        bad[0] = 0b11_00_00_00;
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(bad.AsSpan(128 * 128 / 4), 1f);
        ModelFileException ex = Assert.Throws<ModelFileException>(() => Load(GgufBuilder.TinyBitNet().WithTensor("blk.1.attn_q.weight", t => t with { Data = bad })));
        Assert.Equal(ModelFileErrorCodes.TensorData, ex.Code);
    }
}

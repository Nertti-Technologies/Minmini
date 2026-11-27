using Xunit;

namespace Minmini.Kernels.Tests;

/// <summary>
/// Decision 52: every kernel's batch product equals its single-token product, and the scalar kernel's, for every token
/// of the batch: random data at token counts on both sides of the 4-token tiles, extreme activations, the overflow
/// bound and the argument checks. Kernels this CPU cannot run are skipped as in <see cref="SimdTernaryKernelTests"/>.
/// </summary>
public sealed class BatchTernaryKernelTests
{
    private static readonly ScalarTernaryKernel s_scalar = new();

    public static TheoryData<string> All() => [.. KernelSelector.Candidates.Select(c => c.Name)];

    public static TheoryData<string, int, int, int> RandomCases()
    {
        var cases = new TheoryData<string, int, int, int>();
        foreach (string kernel in KernelSelector.Candidates.Select(c => c.Name))
        {
            foreach ((int length, int rows) in new[] { (128, 1), (640, 7), (2560, 5), (1152, 13) })
            {
                // 1 to 9 tokens: whole tiles, partial tiles and one token; 16 is the forward pass's batch size
                // (ForwardPass.MaxBatch); 65 passes the AVX2 stack limit.
                foreach (int tokens in new[] { 1, 2, 3, 4, 5, 8, 9, 16, 65 })
                {
                    cases.Add(kernel, length, rows, tokens);
                }
            }
        }

        return cases;
    }

    // Each token's column of the batch output against MultiplyRows of the same kernel and of the scalar kernel.
    private static void AssertEqualsSingle(ITernaryKernel kernel, byte[] packed, sbyte[] x, int tokens, int rows)
    {
        int rowLength = x.Length / tokens;
        int[] batch = new int[rows * tokens];
        kernel.MultiplyRowsBatch(packed, x, tokens, batch);
        int[] single = new int[rows];
        int[] scalar = new int[rows];
        for (int t = 0; t < tokens; t++)
        {
            kernel.MultiplyRows(packed, x.AsSpan(t * rowLength, rowLength), single);
            s_scalar.MultiplyRows(packed, x.AsSpan(t * rowLength, rowLength), scalar);
            int[] column = [.. Enumerable.Range(0, rows).Select(r => batch[(r * tokens) + t])];
            Assert.Equal(scalar, single);
            Assert.Equal(single, column);
        }
    }

    [Theory]
    [MemberData(nameof(RandomCases))]
    public void Random_batches_equal_single_tokens(string name, int rowLength, int rows, int tokens)
    {
        ITernaryKernel kernel = SimdTernaryKernelTests.Kernel(name);
        var random = new Random((rowLength * 31) + (rows * 7) + tokens);
        byte[] packed = new byte[rows * rowLength / 4];
        for (int i = 0; i < packed.Length; i++)
        {
            packed[i] = (byte)(random.Next(3) | (random.Next(3) << 2) | (random.Next(3) << 4) | (random.Next(3) << 6));
        }

        sbyte[] x = new sbyte[tokens * rowLength];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (sbyte)random.Next(-128, 128);
        }

        AssertEqualsSingle(kernel, packed, x, tokens, rows);
    }

    [Theory]
    [MemberData(nameof(All))]
    public void Extreme_activations_equal_single_tokens(string name)
    {
        ITernaryKernel kernel = SimdTernaryKernelTests.Kernel(name);
        const int Length = 640;
        byte[] packed = [.. Enumerable.Repeat((byte)0x00, Length / 4), .. Enumerable.Repeat((byte)0x55, Length / 4),
            .. Enumerable.Repeat((byte)0xAA, Length / 4), .. Enumerable.Repeat((byte)0x24, Length / 4)];

        // Five tokens, each a different extreme: a full tile and one token in the next.
        sbyte[] x = [.. new sbyte[] { -128, 127, -1, 0 }.SelectMany(v => Enumerable.Repeat(v, Length)),
            .. Enumerable.Range(0, Length).Select(i => (sbyte)(i % 2 == 0 ? -128 : 127))];
        AssertEqualsSingle(kernel, packed, x, 5, 4);

        // Code 3 (refused at load, MN1010) reaches the largest AVX2 bounds.
        AssertEqualsSingle(kernel, [.. Enumerable.Repeat((byte)0xFF, Length / 4)], x, 5, 1);
    }

    // The single-token bound holds per token: five tokens at the longest row, alternating -128 and 127, so every
    // accumulator of a full tile and the next tile's first reach the extreme sums and the AVX2 wrap (review note 3).
    [Theory]
    [MemberData(nameof(All))]
    public void Sums_exactly_at_the_overflow_bound(string name)
    {
        ITernaryKernel kernel = SimdTernaryKernelTests.Kernel(name);
        int rowLength = ScalarTernaryKernel.MaxRowLength / 128 * 128;
        const int Tokens = 5;
        sbyte[] x = new sbyte[Tokens * rowLength];
        for (int t = 0; t < Tokens; t++)
        {
            x.AsSpan(t * rowLength, rowLength).Fill(t % 2 == 0 ? (sbyte)-128 : (sbyte)127);
        }

        foreach ((byte codes, long digit) in new[] { ((byte)0xAA, 1L), ((byte)0x00, -1L) })
        {
            byte[] packed = new byte[rowLength / 4];
            Array.Fill(packed, codes);
            int[] output = new int[Tokens];
            kernel.MultiplyRowsBatch(packed, x, Tokens, output);
            for (int t = 0; t < Tokens; t++)
            {
                Assert.Equal(digit * (t % 2 == 0 ? -128 : 127) * rowLength, output[t]);
            }
        }
    }

    [Theory]
    [MemberData(nameof(All))]
    public void Rejects_bad_batches(string name)
    {
        ITernaryKernel kernel = SimdTernaryKernelTests.Kernel(name);
        Assert.Throws<ArgumentOutOfRangeException>(() => kernel.MultiplyRowsBatch(new byte[32], new sbyte[128], 0, new int[1]));
        Assert.Throws<ArgumentException>(() => kernel.MultiplyRowsBatch(new byte[32], new sbyte[256], 2, new int[1]));
        Assert.Throws<ArgumentException>(() => kernel.MultiplyRowsBatch(new byte[32], new sbyte[384], 2, new int[2]));
        Assert.Throws<ArgumentException>(() => kernel.MultiplyRowsBatch(new byte[31], new sbyte[256], 2, new int[2]));
    }
}

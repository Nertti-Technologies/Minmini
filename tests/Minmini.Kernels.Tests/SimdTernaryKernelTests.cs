using Xunit;

namespace Minmini.Kernels.Tests;

/// <summary>
/// P3-T04 (ADR-003, exact equality): every SIMD kernel this CPU can run returns the scalar kernel's integers bit for
/// bit: random weights and activations, maximum and minimum activations, row lengths of odd block counts and row counts,
/// and the longest row the kernels accept. A kernel this CPU cannot run is skipped, not passed: the M3 Max runs both
/// NEON kernels; the x64 CI runners run AVX2.
/// </summary>
public sealed class SimdTernaryKernelTests
{
    private static readonly ScalarTernaryKernel s_scalar = new();

    public static TheoryData<string> Simd() => [.. KernelSelector.Candidates.Select(c => c.Name).Where(n => n != "scalar")];

    internal static ITernaryKernel Kernel(string name)
    {
        KernelSelector.Candidate candidate = KernelSelector.Candidates.Single(c => c.Name == name);
        if (!candidate.Supports(CpuFeatures.Detect()))
        {
            // CI names the kernels each runner must run, so a runner losing a feature fails instead of skipping.
            string[] required = (Environment.GetEnvironmentVariable("MINMINI_REQUIRED_KERNELS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            Assert.False(required.Contains(name), $"This runner must run the {name} kernel, but its CPU reports {CpuFeatures.Detect()}.");
            Assert.Skip($"This CPU ({CpuFeatures.Detect()}) cannot run the {name} kernel.");
        }

        return candidate.Create();
    }

    private static void AssertEqualsScalar(ITernaryKernel kernel, byte[] packed, sbyte[] x, int rows)
    {
        int[] expected = new int[rows];
        int[] actual = new int[rows];
        s_scalar.MultiplyRows(packed, x, expected);
        kernel.MultiplyRows(packed, x, actual);
        Assert.Equal(expected, actual);
    }

    // Every 2-bit code 0, 1 or 2, as a validated model holds.
    private static byte[] RandomCodes(Random random, int bytes)
    {
        byte[] packed = new byte[bytes];
        for (int i = 0; i < packed.Length; i++)
        {
            packed[i] = (byte)(random.Next(3) | (random.Next(3) << 2) | (random.Next(3) << 4) | (random.Next(3) << 6));
        }

        return packed;
    }

    public static TheoryData<string, int, int> RandomCases()
    {
        var cases = new TheoryData<string, int, int>();
        foreach (string kernel in KernelSelector.Candidates.Select(c => c.Name).Where(n => n != "scalar"))
        {
            // One to 54 blocks of 128: odd block counts (a block is two NEON vectors, one AVX2 vector of weights),
            // the official model's 2,560 and 6,912, and row counts that are not multiples of anything.
            foreach ((int length, int rows) in new[] { (128, 1), (384, 3), (640, 7), (2560, 5), (6912, 2), (1152, 13) })
            {
                cases.Add(kernel, length, rows);
            }
        }

        return cases;
    }

    [Theory]
    [MemberData(nameof(RandomCases))]
    public void Random_weights_and_activations_equal_scalar(string name, int rowLength, int rows)
    {
        ITernaryKernel kernel = Kernel(name);
        var random = new Random((rowLength * 31) + rows);
        byte[] packed = RandomCodes(random, rows * rowLength / 4);
        sbyte[] x = new sbyte[rowLength];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (sbyte)random.Next(-128, 128);
        }

        AssertEqualsScalar(kernel, packed, x, rows);
    }

    // Extreme activations against all-minus-one, all-zero, all-plus-one and mixed rows.
    [Theory]
    [MemberData(nameof(Simd))]
    public void Extreme_activations_equal_scalar(string name)
    {
        ITernaryKernel kernel = Kernel(name);
        const int Length = 640;
        byte[] packed = [.. Enumerable.Repeat((byte)0x00, Length / 4), .. Enumerable.Repeat((byte)0x55, Length / 4),
            .. Enumerable.Repeat((byte)0xAA, Length / 4), .. Enumerable.Repeat((byte)0x24, Length / 4)];
        foreach (sbyte value in new sbyte[] { -128, 127, -1, 0 })
        {
            AssertEqualsScalar(kernel, packed, [.. Enumerable.Repeat(value, Length)], 4);
        }

        // Code 3 cannot occur in a validated model (MN1010 at load), but the kernels still agree with scalar on it,
        // which reaches the largest bounds the AVX2 remarks state (P3 code review C-3).
        byte[] invalid = [.. Enumerable.Repeat((byte)0xFF, Length / 4)];
        foreach (sbyte value in new sbyte[] { -128, 127 })
        {
            AssertEqualsScalar(kernel, invalid, [.. Enumerable.Repeat(value, Length)], 1);
        }

        sbyte[] alternating = [.. Enumerable.Range(0, Length).Select(i => (sbyte)(i % 2 == 0 ? -128 : 127))];
        AssertEqualsScalar(kernel, packed, alternating, 4);
    }

    // The accumulator bound in each kernel's remarks, at the longest row the kernels accept: all-minus-one or
    // all-plus-one weights times -128 or 127 everywhere reach the largest sums in size. For AVX2, all-plus-one (code 2)
    // times -128 also wraps its 32-bit code sum, which the final subtraction must undo exactly.
    [Theory]
    [MemberData(nameof(Simd))]
    public void Sums_exactly_at_the_overflow_bound(string name)
    {
        ITernaryKernel kernel = Kernel(name);
        int rowLength = ScalarTernaryKernel.MaxRowLength / 128 * 128;
        foreach ((byte codes, sbyte activation, long perWeight) in new[] { ((byte)0xAA, (sbyte)-128, -128L), ((byte)0x00, (sbyte)-128, 128L), ((byte)0xAA, (sbyte)127, 127L), ((byte)0x00, (sbyte)127, -127L) })
        {
            byte[] packed = new byte[rowLength / 4];
            Array.Fill(packed, codes);
            sbyte[] x = new sbyte[rowLength];
            Array.Fill(x, activation);
            int[] output = new int[1];
            kernel.MultiplyRows(packed, x, output);
            Assert.Equal(perWeight * rowLength, output[0]);
        }
    }

    // The same argument checks as scalar, so every kernel rejects the same inputs.
    [Theory]
    [MemberData(nameof(Simd))]
    public void Rejects_what_scalar_rejects(string name)
    {
        ITernaryKernel kernel = Kernel(name);
        Assert.Throws<ArgumentException>(() => kernel.MultiplyRows(new byte[24], new sbyte[96], new int[1]));
        Assert.Throws<ArgumentException>(() => kernel.MultiplyRows(new byte[31], new sbyte[128], new int[1]));
        Assert.Throws<ArgumentException>(() => kernel.MultiplyRows(new byte[32], Array.Empty<sbyte>(), new int[1]));
    }
}

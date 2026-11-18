using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using Xunit;

namespace Minmini.Kernels.Tests;

/// <summary>P3-T01: run-time CPU detection and kernel selection (ADR-003).</summary>
public sealed class KernelSelectorTests
{
    private sealed class FakeKernel(string name) : ITernaryKernel
    {
        public string Name { get; } = name;

        public void MultiplyRows(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, Span<int> output) =>
            throw new NotSupportedException();
    }

    private static readonly KernelSelector.Candidate s_neon = new("neon", f => f.Neon, () => new FakeKernel("neon"));
    private static readonly KernelSelector.Candidate s_avx2 = new("avx2", f => f.Avx2, () => new FakeKernel("avx2"));

    private static IReadOnlyList<KernelSelector.Candidate> WithSimd => [s_neon, s_avx2, .. KernelSelector.Candidates];

    [Fact]
    public void Detection_matches_what_the_runtime_reports()
    {
        CpuFeatures features = CpuFeatures.Detect();
        Assert.Equal(AdvSimd.Arm64.IsSupported, features.Neon);
        Assert.Equal(Dp.IsSupported, features.NeonDotProduct);
        Assert.Equal(Avx2.IsSupported, features.Avx2);
    }

    [Fact]
    public void Scalar_is_the_last_candidate_and_supports_every_cpu()
    {
        KernelSelector.Candidate scalar = KernelSelector.Candidates[^1];
        Assert.Equal("scalar", scalar.Name);
        Assert.True(scalar.Supports(CpuFeatures.None));
        Assert.IsType<ScalarTernaryKernel>(scalar.Create());
    }

    // Until P3-T02 and P3-T03 add SIMD kernels, every CPU gets the scalar kernel.
    [Fact]
    public void Today_every_cpu_gets_the_scalar_kernel()
    {
        Assert.Equal("scalar", KernelSelector.Select().Name);
        Assert.Equal("scalar", KernelSelector.Select(new CpuFeatures(true, true, true), KernelSelector.Candidates).Name);
    }

    [Theory]
    [InlineData(true, false, false, "neon")]
    [InlineData(true, true, false, "neon")]
    [InlineData(false, false, true, "avx2")]
    [InlineData(false, false, false, "scalar")]
    public void The_first_supported_candidate_wins(bool neon, bool dotProduct, bool avx2, string expected) =>
        Assert.Equal(expected, KernelSelector.Select(new CpuFeatures(neon, dotProduct, avx2), WithSimd).Name);

    [Fact]
    public void A_list_without_scalar_that_fits_nothing_is_a_programming_error() =>
        Assert.Throws<InvalidOperationException>(() => KernelSelector.Select(CpuFeatures.None, [s_neon, s_avx2]));

    [Theory]
    [InlineData(false, false, false, "none")]
    [InlineData(true, true, false, "neon dotprod")]
    [InlineData(false, false, true, "avx2")]
    public void Features_print_as_a_short_list(bool neon, bool dotProduct, bool avx2, string expected) =>
        Assert.Equal(expected, new CpuFeatures(neon, dotProduct, avx2).ToString());
}

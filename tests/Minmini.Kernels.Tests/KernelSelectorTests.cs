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

        public void MultiplyRowsBatch(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, int tokens, Span<int> output) =>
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

    // P3-R1 m3: on a CPU with every feature, swapped flags would still match. This switches one feature off with the
    // runtime's own knob in a child run of this test executable, and checks that only the matching flag changes.
    [Fact]
    public void Each_flag_follows_its_own_runtime_switch()
    {
        (string knob, string expect, string kernel) = Dp.IsSupported ? ("DOTNET_EnableArm64Dp", "neon", "neon")
            : Avx2.IsSupported ? ("DOTNET_EnableAVX2", "none", "scalar")
            : (null!, null!, null!);
        if (knob is null)
        {
            Assert.Skip("Needs a CPU with the dot-product extension or AVX2 to switch one off.");
            return;
        }

        // The test project's own executable (an Exe project has one beside its assembly), whatever hosts this run.
        string executable = Path.ChangeExtension(typeof(KernelSelectorTests).Assembly.Location, OperatingSystem.IsWindows() ? ".exe" : null);
        var start = new System.Diagnostics.ProcessStartInfo(executable)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            Environment = { [knob] = "0", ["MINMINI_EXPECTED_FEATURES"] = expect, ["MINMINI_EXPECTED_KERNEL"] = kernel },
        };
        start.ArgumentList.Add("-method");
        start.ArgumentList.Add("*" + nameof(Child_reports_the_expected_features));
        using var child = System.Diagnostics.Process.Start(start)!;
        string log = child.StandardOutput.ReadToEnd() + child.StandardError.ReadToEnd();
        child.WaitForExit();
        Assert.True(child.ExitCode == 0, log);
        Assert.Contains("Total: 1, Errors: 0, Failed: 0, Skipped: 0", log, StringComparison.Ordinal);
    }

    // Runs only as the child above; elsewhere it has nothing to check.
    [Fact]
    public void Child_reports_the_expected_features()
    {
        string? expected = Environment.GetEnvironmentVariable("MINMINI_EXPECTED_FEATURES");
        if (expected is null)
        {
            Assert.Skip("Runs only as the child of " + nameof(Each_flag_follows_its_own_runtime_switch) + ".");
            return;
        }

        Assert.Equal(expected, CpuFeatures.Detect().ToString());

        // With the feature switched off, selection falls back to the next kernel rather than failing.
        Assert.Equal(Environment.GetEnvironmentVariable("MINMINI_EXPECTED_KERNEL"), KernelSelector.Select().Name);
    }

    [Fact]
    public void Scalar_is_the_last_candidate_and_supports_every_cpu()
    {
        KernelSelector.Candidate scalar = KernelSelector.Candidates[^1];
        Assert.Equal("scalar", scalar.Name);
        Assert.True(scalar.Supports(CpuFeatures.None));
        Assert.IsType<ScalarTernaryKernel>(scalar.Create());
    }

    // P3-T02, P3-T03: the real candidates, fastest supported first.
    [Theory]
    [InlineData(true, true, false, "neon-dot")]
    [InlineData(true, false, false, "neon")]
    [InlineData(false, false, true, "avx2")]
    [InlineData(false, false, false, "scalar")]
    public void Each_cpu_gets_its_fastest_kernel(bool neon, bool dotProduct, bool avx2, string expected) =>
        Assert.Equal(expected, KernelSelector.Select(new CpuFeatures(neon, dotProduct, avx2), KernelSelector.Candidates).Name);

    [Fact]
    public void This_cpu_gets_the_kernel_its_features_call_for()
    {
        string expected = Dp.IsSupported ? "neon-dot" : AdvSimd.Arm64.IsSupported ? "neon" : Avx2.IsSupported ? "avx2" : "scalar";
        Assert.Equal(expected, KernelSelector.Select().Name);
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

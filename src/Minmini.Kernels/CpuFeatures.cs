using System.Runtime.Intrinsics.Arm;

namespace Minmini.Kernels;

/// <summary>
/// The CPU instructions the SIMD kernels can use, as the .NET runtime reports them. The runtime also answers false
/// for features switched off with its configuration knobs (for example <c>DOTNET_EnableAVX2=0</c>), so those turn a
/// SIMD kernel off without any setting of Minmini's own.
/// </summary>
/// <remarks>
/// Couples to: the hardware-intrinsic <c>IsSupported</c> flags in System.Runtime.Intrinsics (ADR-002 allows these
/// only in this project). Why: they are the runtime's own, JIT-aware answer to which instructions are safe to emit;
/// reading CPUID or /proc/cpuinfo ourselves could claim a feature the runtime will not use. Without it: selection
/// would see no features and every CPU would use the scalar kernel, which is slower but still correct.
/// </remarks>
/// <param name="Neon">ARM64 Advanced SIMD (NEON), present on every ARM64 CPU .NET supports.</param>
/// <param name="NeonDotProduct">The ARMv8.2 dot-product extension (SDOT), which older cores such as the Cortex-A72 lack.</param>
/// <param name="Avx2">x86-64 AVX2.</param>
internal sealed record CpuFeatures(bool Neon, bool NeonDotProduct, bool Avx2)
{
    /// <summary>No SIMD features: what a CPU outside both families looks like, and what tests use for the fallback.</summary>
    public static CpuFeatures None { get; } = new(false, false, false);

    /// <summary>The features of the CPU this process runs on.</summary>
    public static CpuFeatures Detect() => new(AdvSimd.Arm64.IsSupported, Dp.IsSupported, System.Runtime.Intrinsics.X86.Avx2.IsSupported);

    /// <summary>The detected features as a short list for logs and reports, for example <c>neon dotprod</c> or <c>none</c>.</summary>
    public override string ToString()
    {
        string features = string.Join(' ', new[] { Neon ? "neon" : null, NeonDotProduct ? "dotprod" : null, Avx2 ? "avx2" : null }.OfType<string>());
        return features.Length == 0 ? "none" : features;
    }
}

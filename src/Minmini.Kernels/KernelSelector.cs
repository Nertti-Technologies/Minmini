namespace Minmini.Kernels;

/// <summary>
/// Chooses the ternary kernel for a CPU (ADR-003): the first kernel, in order of preference, whose required features
/// the CPU has. The scalar kernel needs none and comes last, so every CPU gets a kernel. The choice is reported
/// through the kernel's <see cref="ITernaryKernel.Name"/> in <c>ModelInfo.Kernel</c>, so falling back to scalar is
/// never silent.
/// </summary>
internal static class KernelSelector
{
    /// <summary>A kernel and the CPU features it needs.</summary>
    internal sealed record Candidate(string Name, Func<CpuFeatures, bool> Supports, Func<ITernaryKernel> Create);

    /// <summary>
    /// Kernels in order of preference, fastest first; each equals the scalar kernel bit for bit (P3-T04). A CPU is
    /// either ARM64 or x86-64, so at most one SIMD family applies; within NEON, the dot-product kernel comes first.
    /// </summary>
    internal static IReadOnlyList<Candidate> Candidates { get; } =
    [
        new("neon-dot", f => f.Neon && f.NeonDotProduct, () => new NeonTernaryKernel(dotProduct: true)),
        new("neon", f => f.Neon, () => new NeonTernaryKernel(dotProduct: false)),
        new("avx2", f => f.Avx2, () => new Avx2TernaryKernel()),
        new("scalar", _ => true, () => new ScalarTernaryKernel()),
    ];

    /// <summary>
    /// The output-head kernel (decision 51): 128-bit vectors where the runtime accelerates them (every ARM64 and x86-64
    /// CPU unless switched off with its knobs), otherwise scalar. Both give the same bits, so only speed differs.
    /// </summary>
    public static IHalfMatrixKernel SelectHead() => HeadCandidates()[0];

    /// <summary>Every head kernel this runtime can run, fastest first; scalar last. For the kernel benchmark.</summary>
    internal static IReadOnlyList<IHalfMatrixKernel> HeadCandidates() =>
        System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated
            ? [new VectorHalfMatrixKernel(), new ScalarHalfMatrixKernel()]
            : [new ScalarHalfMatrixKernel()];

    /// <summary>The kernel for this CPU, detected once per call; call it once per model load.</summary>
    public static ITernaryKernel Select() => Select(CpuFeatures.Detect(), Candidates);

    /// <summary>The first candidate the features support.</summary>
    internal static ITernaryKernel Select(CpuFeatures features, IReadOnlyList<Candidate> candidates)
    {
        ArgumentNullException.ThrowIfNull(features);
        ArgumentNullException.ThrowIfNull(candidates);
        foreach (Candidate candidate in candidates)
        {
            if (candidate.Supports(features))
            {
                return candidate.Create();
            }
        }

        // The scalar candidate supports every CPU, so only a list without it gets here.
        throw new InvalidOperationException("No kernel supports this CPU; the scalar kernel must always be a candidate.");
    }
}

namespace Minmini.Core;

/// <summary>
/// The SplitMix64 generator (Steele, Lea and Flood, 2014): a 64-bit state advanced by a fixed odd constant and mixed.
/// Used instead of <see cref="Random"/>, whose seeded sequence .NET does not promise to keep, so a seed reproduces
/// the same tokens on every platform and runtime.
/// </summary>
internal struct SplitMix64(ulong seed)
{
    private ulong _state = seed;

    public ulong Next()
    {
        ulong z = _state += 0x9E3779B97F4A7C15;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    /// <summary>A double in [0, 1) from the top 53 bits.</summary>
    public double NextDouble() => (Next() >> 11) * (1.0 / (1UL << 53));
}

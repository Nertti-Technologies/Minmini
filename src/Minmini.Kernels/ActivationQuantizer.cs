namespace Minmini.Kernels;

/// <summary>
/// Converts float activations to int8 and back, following the reference arithmetic step by step so the integers
/// fed to the kernel, and the floats that come out, match it exactly.
/// </summary>
internal static class ActivationQuantizer
{
    // The reference clamps the absolute maximum to this, so an all-zero row does not divide by zero.
    private const double MinAbsMax = 1e-5;

    /// <summary>
    /// Quantizes one row: scale = 127 / max|x| (maximum in double, scale rounded to float), then each value is
    /// x * scale in float, rounded half to even and clamped to [-128, 127]. Returns the scale.
    /// </summary>
    public static float Quantize(ReadOnlySpan<float> values, Span<sbyte> destination)
    {
        if (destination.Length != values.Length)
        {
            throw new ArgumentException($"The destination has {destination.Length} elements; the source has {values.Length}.", nameof(destination));
        }

        double max = 0;
        foreach (float value in values)
        {
            max = Math.Max(max, Math.Abs((double)value));
        }

        float scale = (float)(127.0 / Math.Max(max, MinAbsMax));
        for (int i = 0; i < values.Length; i++)
        {
            float scaled = values[i] * scale;
            destination[i] = (sbyte)Math.Clamp(MathF.Round(scaled, MidpointRounding.ToEven), -128f, 127f);
        }

        return scale;
    }

    /// <summary>
    /// Converts a kernel dot product to the float output: dot / activationScale * weightScale, in float, in that
    /// order. The reference computes (float)sum_of_codes - activation_sum first. For rows of up to 66,052 weights
    /// (2^24 / 254) both are integers below 2^24, so that difference is exact in float and equals (float)dot; the
    /// official model's longest row is 6,912. Longer rows can round differently from the reference.
    /// </summary>
    public static float Rescale(int dot, float activationScale, float weightScale) => (float)dot / activationScale * weightScale;
}

namespace Minmini;

/// <summary>
/// The float operations of the forward pass. Each follows the reference's arithmetic step by step (where it sums in
/// double, which float functions it calls, and in which order it multiplies), because the parity tests compare
/// against it; prep notes §8 record the source of each step.
/// </summary>
internal static class TransformerMath
{
    /// <summary>
    /// RMS normalisation: squares summed in double, mean rounded to float, scale = 1 / sqrt(mean + eps), then
    /// y = x * scale and y * weight as two separate float multiplications.
    /// </summary>
    public static void RmsNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, float epsilon, Span<float> output)
    {
        double sum = 0;
        foreach (float value in x)
        {
            sum += value * value;
        }

        float mean = (float)(sum / x.Length);
        float scale = 1f / MathF.Sqrt(mean + epsilon);
        for (int i = 0; i < x.Length; i++)
        {
            float y = x[i] * scale;
            output[i] = y * weight[i];
        }
    }

    /// <summary>
    /// Rotary positions, NeoX variant: element i pairs with element i + dimensions / 2. The angle starts at the
    /// position and is multiplied by base^(-2 / dimensions) once per pair, in float, as the reference does, rather than
    /// computed with a power per pair.
    /// </summary>
    public static void RopeNeox(Span<float> head, int position, int dimensions, float frequencyBase)
    {
        Span<float> cos = stackalloc float[dimensions / 2];
        Span<float> sin = stackalloc float[dimensions / 2];
        RopeAngles(position, dimensions, frequencyBase, cos, sin);
        RopeNeox(head, cos, sin);
    }

    /// <summary>
    /// The cosines and sines <see cref="RopeNeox(Span{float}, int, int, float)"/> uses for one position, by the same
    /// float operations in the same order, so applying them gives the same bits. They depend only on the position, so
    /// the forward pass computes them once per token rather than once per head and block (P1-R3f).
    /// </summary>
    public static void RopeAngles(int position, int dimensions, float frequencyBase, Span<float> cos, Span<float> sin)
    {
        int half = dimensions / 2;
        float thetaScale = MathF.Pow(frequencyBase, -2f / dimensions);
        float theta = position;
        for (int i = 0; i < half; i++)
        {
            cos[i] = MathF.Cos(theta);
            sin[i] = MathF.Sin(theta);
            theta *= thetaScale;
        }
    }

    /// <summary>Rotates one head by precomputed angles from <see cref="RopeAngles"/>.</summary>
    public static void RopeNeox(Span<float> head, ReadOnlySpan<float> cos, ReadOnlySpan<float> sin)
    {
        int half = cos.Length;
        for (int i = 0; i < half; i++)
        {
            float x0 = head[i];
            float x1 = head[i + half];
            head[i] = (x0 * cos[i]) - (x1 * sin[i]);
            head[i + half] = (x0 * sin[i]) + (x1 * cos[i]);
        }
    }

    /// <summary>Softmax in place: float maximum, exp(x - max), sum in double, then multiplied by 1 / sum.</summary>
    public static void Softmax(Span<float> values)
    {
        float max = float.NegativeInfinity;
        foreach (float value in values)
        {
            max = MathF.Max(max, value);
        }

        double sum = 0;
        for (int i = 0; i < values.Length; i++)
        {
            float e = MathF.Exp(values[i] - max);
            values[i] = e;
            sum += e;
        }

        float inverse = (float)(1.0 / sum);
        for (int i = 0; i < values.Length; i++)
        {
            values[i] *= inverse;
        }
    }

    /// <summary>Float dot product of half-precision weights with float activations.</summary>
    public static float Dot(ReadOnlySpan<Half> weights, ReadOnlySpan<float> x)
    {
        float sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            sum += (float)weights[i] * x[i];
        }

        return sum;
    }
}

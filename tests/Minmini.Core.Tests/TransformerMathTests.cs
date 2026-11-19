using Xunit;

namespace Minmini.Core.Tests;

public sealed class TransformerMathTests
{
    private static void Rope(Span<float> head, int position, int dimensions, float frequencyBase)
    {
        float[] cos = new float[dimensions / 2], sin = new float[dimensions / 2];
        TransformerMath.RopeAngles(position, dimensions, frequencyBase, cos, sin);
        TransformerMath.RopeNeox(head, cos, sin);
    }

    [Fact]
    public void RmsNorm_divides_by_the_root_mean_square_then_applies_the_weight()
    {
        float[] output = new float[4];
        TransformerMath.RmsNorm([1f, 2f, 3f, 4f], [1f, 1f, 2f, 0.5f], 0f, output);
        float scale = 1f / MathF.Sqrt(7.5f);
        Assert.Equal([1f * scale, 2f * scale, 3f * scale * 2f, 4f * scale * 0.5f], output);
    }

    [Fact]
    public void Rope_at_position_0_is_the_identity()
    {
        float[] head = [1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f];
        Rope(head, 0, 8, 10_000f);
        Assert.Equal([1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f], head);
    }

    [Fact]
    public void Rope_pairs_element_i_with_i_plus_half()
    {
        float[] head = new float[8];
        head[1] = 1f;
        Rope(head, 3, 8, 10_000f);

        // Pair 1 turns by 3 * base^(-2/8).
        double angle = 3 * Math.Pow(10_000, -2.0 / 8);
        Assert.Equal(Math.Cos(angle), head[1], 5);
        Assert.Equal(Math.Sin(angle), head[5], 5);
        Assert.All(head.Where((_, i) => i is not (1 or 5)), v => Assert.Equal(0f, v));
    }

    [Fact]
    public void Rope_only_rotates_the_given_dimensions()
    {
        float[] head = [1f, 1f, 1f, 1f, 9f, 9f];
        Rope(head.AsSpan(0, 4), 5, 4, 10_000f);
        Assert.Equal(9f, head[4]);
        Assert.Equal(9f, head[5]);
    }

    [Fact]
    public void Softmax_sums_to_one_and_survives_large_values()
    {
        float[] values = [1000f, 1001f, 999f];
        TransformerMath.Softmax(values);
        Assert.Equal(1.0, values.Sum(v => (double)v), 5);
        Assert.True(values[1] > values[0] && values[0] > values[2]);
    }

    [Fact]
    public void Softmax_of_one_value_is_one()
    {
        float[] values = [-3.5f];
        TransformerMath.Softmax(values);
        Assert.Equal(1f, values[0]);
    }

    // P1-R3f: angles computed once per position and applied per head give the bits of the original per-head loop,
    // kept here as written before the change, at the official model's sizes.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(37)]
    [InlineData(4095)]
    public void Precomputed_angles_rotate_like_the_original_loop(int position)
    {
        const int Dimensions = 128;
        const float Base = 500_000f;
        float[] original = [.. Enumerable.Range(0, Dimensions).Select(i => MathF.Sin(i * 0.7f) * 3f)];
        float[] rotated = [.. original];

        int half = Dimensions / 2;
        float thetaScale = MathF.Pow(Base, -2f / Dimensions);
        float theta = position;
        for (int i = 0; i < half; i++)
        {
            float cos = MathF.Cos(theta);
            float sin = MathF.Sin(theta);
            float x0 = original[i];
            float x1 = original[i + half];
            original[i] = (x0 * cos) - (x1 * sin);
            original[i + half] = (x0 * sin) + (x1 * cos);
            theta *= thetaScale;
        }

        float[] cosines = new float[half], sines = new float[half];
        TransformerMath.RopeAngles(position, Dimensions, Base, cosines, sines);
        TransformerMath.RopeNeox(rotated, cosines, sines);
        Assert.Equal(original.Select(BitConverter.SingleToInt32Bits), rotated.Select(BitConverter.SingleToInt32Bits));
    }
}

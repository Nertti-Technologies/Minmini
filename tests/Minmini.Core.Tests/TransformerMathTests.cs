using Xunit;

namespace Minmini.Core.Tests;

public sealed class TransformerMathTests
{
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
        TransformerMath.RopeNeox(head, 0, 8, 10_000f);
        Assert.Equal([1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f], head);
    }

    [Fact]
    public void Rope_pairs_element_i_with_i_plus_half()
    {
        float[] head = new float[8];
        head[1] = 1f;
        TransformerMath.RopeNeox(head, 3, 8, 10_000f);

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
        TransformerMath.RopeNeox(head.AsSpan(0, 4), 5, 4, 10_000f);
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
}

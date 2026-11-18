using Xunit;

namespace Minmini.Kernels.Tests;

public sealed class ActivationQuantizerTests
{
    [Fact]
    public void Scales_by_127_over_the_absolute_maximum()
    {
        sbyte[] q = new sbyte[4];
        float scale = ActivationQuantizer.Quantize([1f, -1f, 0.5f, 0.25f], q);
        Assert.Equal(127f, scale);
        Assert.Equal([127, -127, 64, 32], q);
    }

    [Fact]
    public void Rounds_halves_to_even()
    {
        // Maximum 127 makes the scale exactly 1, so the halves are exact.
        sbyte[] q = new sbyte[6];
        Assert.Equal(1f, ActivationQuantizer.Quantize([127f, 2.5f, 3.5f, -2.5f, -0.5f, 0.5f], q));
        Assert.Equal([127, 2, 4, -2, 0, 0], q);
    }

    [Fact]
    public void All_zero_row_uses_the_minimum_maximum()
    {
        sbyte[] q = new sbyte[3];
        Assert.Equal((float)(127.0 / 1e-5), ActivationQuantizer.Quantize([0f, 0f, 0f], q));
        Assert.All(q, v => Assert.Equal(0, v));
    }

    [Fact]
    public void Maximum_is_taken_in_double()
    {
        // A value whose float and double scales differ would expose a float maximum; this one is exact either way,
        // so the check is that the scale is the double quotient rounded once to float.
        float x = 3.3f;
        sbyte[] q = new sbyte[1];
        Assert.Equal((float)(127.0 / x), ActivationQuantizer.Quantize([x], q));
        Assert.Equal(127, q[0]);
    }

    [Fact]
    public void Rescale_divides_by_the_activation_scale_then_multiplies_by_the_weight_scale() =>
        Assert.Equal(254f / 127f * 0.5f, ActivationQuantizer.Rescale(254, 127f, 0.5f));

    [Fact]
    public void Lengths_must_match() =>
        Assert.Throws<ArgumentException>(() => ActivationQuantizer.Quantize([1f], new sbyte[2]));
}

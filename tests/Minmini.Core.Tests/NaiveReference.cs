using Minmini.Gguf;
using Minmini.Kernels;

namespace Minmini.Core.Tests;

/// <summary>
/// A second, deliberately plain implementation of the forward pass in double precision, written from the model
/// description rather than from ForwardPass: unpacked weights, a power per rotary pair, no half-precision rounding.
/// It shares the int8 activation quantization (whose rounding dominates any difference), the I2_S unpacking and
/// the loaded weights, so it checks the wiring of the forward pass, not those; the parity tests check them against
/// the reference. It rotates whole heads, so it assumes the rotary dimension equals the head dimension, as in the
/// official and tiny models.
/// </summary>
internal static class NaiveReference
{
    public static double[][] Run(BitNetWeights w, int[] tokens)
    {
        BitNetHyperparameters p = w.Hyperparameters;
        int e = p.EmbeddingLength, hd = e / p.HeadCount, group = p.HeadCount / p.KeyValueHeadCount;
        var keys = new List<double[]>[p.BlockCount];
        var values = new List<double[]>[p.BlockCount];
        for (int b = 0; b < p.BlockCount; b++)
        {
            keys[b] = [];
            values[b] = [];
        }

        var result = new double[tokens.Length][];
        for (int pos = 0; pos < tokens.Length; pos++)
        {
            double[] x = [.. Enumerable.Range(0, e).Select(i => (double)(float)w.Embedding[(tokens[pos] * e) + i])];
            for (int b = 0; b < p.BlockCount; b++)
            {
                BitNetBlock blk = w.Blocks[b];
                double[] h = Norm(x, blk.AttentionNorm, p.RmsNormEpsilon);
                double[] q = Linear(blk.Query, h), k = Linear(blk.Key, h), v = Linear(blk.Value, h);
                for (int head = 0; head < p.HeadCount; head++)
                {
                    Rope(q, head * hd, hd, pos, p.RopeFrequencyBase);
                }

                for (int head = 0; head < p.KeyValueHeadCount; head++)
                {
                    Rope(k, head * hd, hd, pos, p.RopeFrequencyBase);
                }

                keys[b].Add(k);
                values[b].Add(v);
                double[] attention = new double[e];
                for (int head = 0; head < p.HeadCount; head++)
                {
                    int kv = head / group * hd;
                    double[] scores = [.. keys[b].Select(key => Enumerable.Range(0, hd).Sum(d => q[(head * hd) + d] * key[kv + d]) / Math.Sqrt(hd))];
                    double max = scores.Max();
                    double[] weights = [.. scores.Select(s => Math.Exp(s - max))];
                    double total = weights.Sum();
                    for (int d = 0; d < hd; d++)
                    {
                        attention[(head * hd) + d] = Enumerable.Range(0, weights.Length).Sum(j => weights[j] / total * values[b][j][kv + d]);
                    }
                }

                double[] r = Add(x, Linear(blk.AttentionOutput, Norm(attention, blk.AttentionSubNorm, p.RmsNormEpsilon)));
                double[] f = Norm(r, blk.FeedForwardNorm, p.RmsNormEpsilon);
                double[] gate = Linear(blk.Gate, f), up = Linear(blk.Up, f);
                double[] act = [.. gate.Select((g, i) => Math.Max(g, 0) * Math.Max(g, 0) * up[i])];
                x = Add(r, Linear(blk.Down, Norm(act, blk.FeedForwardSubNorm, p.RmsNormEpsilon)));
            }

            double[] o = Norm(x, w.OutputNorm, p.RmsNormEpsilon);
            result[pos] = [.. Enumerable.Range(0, p.VocabularySize).Select(t => Enumerable.Range(0, e).Sum(i => (double)(float)w.Embedding[(t * e) + i] * o[i]))];
        }

        return result;
    }

    private static double[] Norm(double[] x, float[] weight, float eps)
    {
        double rms = Math.Sqrt((x.Sum(v => v * v) / x.Length) + eps);
        return [.. x.Select((v, i) => v / rms * weight[i])];
    }

    private static double[] Linear(TernaryLinear layer, double[] x)
    {
        sbyte[] q = new sbyte[x.Length];
        float activationScale = ActivationQuantizer.Quantize([.. x.Select(v => (float)v)], q);
        sbyte[] row = new sbyte[layer.Inputs];
        double[] output = new double[layer.Outputs];
        for (int r = 0; r < layer.Outputs; r++)
        {
            I2SWeights.UnpackRow(layer.Packed.Slice(r * layer.Inputs / 4, layer.Inputs / 4), row, "test");
            output[r] = Enumerable.Range(0, row.Length).Sum(c => row[c] * (double)q[c]) / activationScale * layer.Scale;
        }

        return output;
    }

    private static void Rope(double[] v, int offset, int dims, int pos, float freqBase)
    {
        for (int i = 0; i < dims / 2; i++)
        {
            double angle = pos * Math.Pow(freqBase, -2.0 * i / dims);
            double a = v[offset + i], b = v[offset + i + (dims / 2)];
            v[offset + i] = (a * Math.Cos(angle)) - (b * Math.Sin(angle));
            v[offset + i + (dims / 2)] = (a * Math.Sin(angle)) + (b * Math.Cos(angle));
        }
    }

    private static double[] Add(double[] a, double[] b) => [.. a.Select((v, i) => v + b[i])];
}

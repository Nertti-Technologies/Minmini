using System.Security.Cryptography;

namespace Minmini.Core;

/// <summary>
/// Picks the next token: repetition penalty over the recent window, then greedy at temperature 0, else top-k, softmax
/// at the temperature, top-p, and a draw from what is left. Ties always go to the lower token ID, so a seed gives the
/// same tokens everywhere. Not thread-safe: one sampler per sequence.
/// </summary>
internal sealed class Sampler : ISampler
{
    private readonly SamplingOptions _options;
    private readonly HashSet<int> _recent = [];
    private SplitMix64 _random;
    private float[] _scores = [];
    private int[] _order = [];
    private double[] _weights = [];

    /// <summary>Creates a sampler; throws MN4001 if an option is out of range.</summary>
    public Sampler(SamplingOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        _options = options;
        _random = new SplitMix64(options.Seed ?? BitConverter.ToUInt64(RandomNumberGenerator.GetBytes(8)));
    }

    /// <inheritdoc />
    public int Sample(ReadOnlySpan<float> logits, ReadOnlySpan<int> history)
    {
        if (logits.IsEmpty)
        {
            throw new ArgumentException("There must be at least one logit.", nameof(logits));
        }

        int n = logits.Length;
        if (_scores.Length < n)
        {
            _scores = new float[n];
            _order = new int[n];
            _weights = new double[n];
        }

        Span<float> scores = _scores.AsSpan(0, n);
        logits.CopyTo(scores);
        for (int i = 0; i < n; i++)
        {
            if (!float.IsFinite(scores[i]))
            {
                throw new GenerationException(
                    GenerationErrorCodes.NonFiniteLogits,
                    $"the model produced a logit that is not a finite number (token {i}). The model file is corrupt or its weights are out of range; use the published BitNet b1.58 GGUF file.");
            }
        }

        Penalize(scores, history);
        if (_options.Temperature == 0f)
        {
            return ArgMax(scores);
        }

        int count = Candidates(scores);
        double maximum = scores[_order[0]];
        double total = 0;
        for (int c = 0; c < count; c++)
        {
            _weights[c] = Math.Exp((scores[_order[c]] - maximum) / _options.Temperature);
            total += _weights[c];
        }

        // Top-p: the shortest run of most likely tokens whose share reaches TopP; at least one.
        double kept = 0;
        int keep = 0;
        while (keep < count && (keep == 0 || kept < _options.TopP * total))
        {
            kept += _weights[keep];
            keep++;
        }

        double target = _random.NextDouble() * kept;
        for (int c = 0; c < keep; c++)
        {
            target -= _weights[c];
            if (target < 0)
            {
                return _order[c];
            }
        }

        return _order[keep - 1];
    }

    private void Penalize(Span<float> scores, ReadOnlySpan<int> history)
    {
        if (_options.RepetitionPenalty == 1f || _options.RepetitionWindow == 0)
        {
            return;
        }

        _recent.Clear();
        foreach (int token in history[Math.Max(0, history.Length - _options.RepetitionWindow)..])
        {
            if ((uint)token >= (uint)scores.Length)
            {
                throw new ArgumentOutOfRangeException(nameof(history), token, $"Token IDs run from 0 to {scores.Length - 1}.");
            }

            if (_recent.Add(token))
            {
                float s = scores[token];
                scores[token] = s > 0 ? s / _options.RepetitionPenalty : s * _options.RepetitionPenalty;
                if (!float.IsFinite(scores[token]))
                {
                    // A finite logit only overflows here through an extreme penalty; sampling on would be silently wrong.
                    throw new GenerationException(
                        GenerationErrorCodes.InvalidOptions,
                        $"RepetitionPenalty {_options.RepetitionPenalty} pushes a score beyond the float range. Use a penalty near 1, for example 1.1.");
                }
            }
        }
    }

    // Fills _order with the candidate IDs, most likely first (lower ID first among equals); returns how many.
    private int Candidates(ReadOnlySpan<float> scores)
    {
        int n = scores.Length;
        int k = _options.TopK == 0 ? n : Math.Min(_options.TopK, n);
        float[] values = _scores;
        Comparison<int> mostLikelyFirst = (a, b) => values[a] != values[b] ? values[b].CompareTo(values[a]) : a.CompareTo(b);
        if (k == n)
        {
            for (int i = 0; i < n; i++)
            {
                _order[i] = i;
            }

            Array.Sort(_order, 0, n, Comparer<int>.Create(mostLikelyFirst));
            return n;
        }

        // The k best in a heap whose root is the worst of them: n log k rather than sorting the whole vocabulary.
        var heap = new PriorityQueue<int, int>(k, Comparer<int>.Create((a, b) => mostLikelyFirst(b, a)));
        for (int i = 0; i < n; i++)
        {
            if (heap.Count < k)
            {
                heap.Enqueue(i, i);
            }
            else if (mostLikelyFirst(i, heap.Peek()) < 0)
            {
                heap.DequeueEnqueue(i, i);
            }
        }

        for (int c = k - 1; c >= 0; c--)
        {
            _order[c] = heap.Dequeue();
        }

        return k;
    }

    private static int ArgMax(ReadOnlySpan<float> scores)
    {
        int best = 0;
        for (int i = 1; i < scores.Length; i++)
        {
            if (scores[i] > scores[best])
            {
                best = i;
            }
        }

        return best;
    }
}

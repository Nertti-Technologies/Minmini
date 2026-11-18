using Minmini.Gguf;
using Minmini.Kernels;

namespace Minmini.Core;

/// <summary>
/// The scalar forward pass of one sequence, one token at a time, with the keys and values of earlier positions kept
/// in half precision as the reference keeps them. Not thread-safe: one instance per sequence.
/// </summary>
/// <remarks>Order of operations: prep notes §8. Half-precision rounding of the cache, of the query and of the
/// attention probabilities follows the reference's x86 path, where the golden data is produced.</remarks>
internal sealed class ForwardPass
{
    private readonly BitNetWeights _weights;
    private readonly ITernaryKernel _kernel;
    private readonly BitNetHyperparameters _p;
    private readonly int _headDimension;
    private readonly int _kvWidth;
    private readonly int _queriesPerKvHead;
    private readonly float _attentionScale;

    // Positions the cache holds before its first growth: 256 x 640 x 2 bytes x 2 x 30 blocks is 19.7 MB for the
    // official model, where the full 4,096-token context would be 315 MB.
    private const int InitialCapacity = 256;

    private readonly int _contextLength;

    // Per block: [position, kvWidth] keys after rotary positions, and values. Grown by doubling, up to the context
    // length, so memory follows the tokens actually processed rather than a length taken from the file.
    private readonly Half[][] _keys;
    private readonly Half[][] _values;
    private int _capacity;

    // Scratch space, sized once.
    private readonly float[] _x, _normed, _q, _k, _v, _attention, _attentionNormed, _projected;
    private readonly float[] _gate, _up, _ffnNormed, _logits;
    private readonly Half[] _queryHalf;
    private float[] _scores;
    private Half[] _probabilities;
    private readonly sbyte[] _quantized;
    private readonly int[] _dots;

    /// <param name="weights">The model.</param>
    /// <param name="kernel">The ternary kernel.</param>
    /// <param name="contextLength">Longest sequence this pass will process, at most the model's context length;
    /// null means the model's.</param>
    /// <param name="initialCapacity">Positions the cache holds before it first grows; tests lower it to exercise
    /// growth.</param>
    public ForwardPass(BitNetWeights weights, ITernaryKernel kernel, int? contextLength = null, int initialCapacity = InitialCapacity)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(kernel);
        _weights = weights;
        _kernel = kernel;
        _p = weights.Hyperparameters;
        _contextLength = contextLength ?? _p.ContextLength;
        ArgumentOutOfRangeException.ThrowIfLessThan(_contextLength, 1, nameof(contextLength));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(_contextLength, _p.ContextLength, nameof(contextLength));
        _headDimension = _p.EmbeddingLength / _p.HeadCount;
        _kvWidth = _headDimension * _p.KeyValueHeadCount;
        _queriesPerKvHead = _p.HeadCount / _p.KeyValueHeadCount;
        _attentionScale = 1f / MathF.Sqrt(_headDimension);

        ArgumentOutOfRangeException.ThrowIfLessThan(initialCapacity, 1);
        _capacity = Math.Min(initialCapacity, _contextLength);
        _keys = new Half[_p.BlockCount][];
        _values = new Half[_p.BlockCount][];
        for (int b = 0; b < _p.BlockCount; b++)
        {
            _keys[b] = new Half[_capacity * _kvWidth];
            _values[b] = new Half[_capacity * _kvWidth];
        }

        int e = _p.EmbeddingLength, ff = _p.FeedForwardLength;
        _x = new float[e];
        _normed = new float[e];
        _q = new float[e];
        _k = new float[_kvWidth];
        _v = new float[_kvWidth];
        _attention = new float[e];
        _attentionNormed = new float[e];
        _projected = new float[e];
        _gate = new float[ff];
        _up = new float[ff];
        _ffnNormed = new float[ff];
        _scores = new float[_capacity];
        _probabilities = new Half[_capacity];
        _queryHalf = new Half[_headDimension];
        _logits = new float[_p.VocabularySize];
        _quantized = new sbyte[Math.Max(e, ff)];
        _dots = new int[Math.Max(e, ff)];
    }

    /// <summary>Number of tokens processed so far; the position of the next token.</summary>
    public int Position { get; private set; }

    /// <summary>
    /// Processes one token at the next position and returns the logits for the token after it. The returned span is
    /// overwritten by the next call.
    /// </summary>
    public ReadOnlySpan<float> Next(int token)
    {
        if ((uint)token >= (uint)_p.VocabularySize)
        {
            throw new ArgumentOutOfRangeException(nameof(token), token, $"Token IDs run from 0 to {_p.VocabularySize - 1}.");
        }

        if (Position >= _contextLength)
        {
            throw new InvalidOperationException($"The sequence has reached the context length of {_contextLength} tokens.");
        }

        if (Position == _capacity)
        {
            Grow();
        }

        int e = _p.EmbeddingLength;
        ReadOnlySpan<Half> row = _weights.Embedding.AsSpan(token * e, e);
        for (int i = 0; i < e; i++)
        {
            _x[i] = (float)row[i];
        }

        for (int b = 0; b < _weights.Blocks.Count; b++)
        {
            Attention(b, _weights.Blocks[b]);
            FeedForward(_weights.Blocks[b]);
        }

        TransformerMath.RmsNorm(_x, _weights.OutputNorm, _p.RmsNormEpsilon, _normed);
        for (int t = 0; t < _p.VocabularySize; t++)
        {
            _logits[t] = TransformerMath.Dot(_weights.Embedding.AsSpan(t * e, e), _normed);
            if (!float.IsFinite(_logits[t]))
            {
                // Weights are checked to be finite at load, so only values too large for float arithmetic get here.
                throw new ModelFileException(
                    ModelFileErrorCodes.TensorData,
                    $"the model produced a logit that is not a finite number at position {Position}. Its weights are out of range; the file is corrupt or not a supported model.");
            }
        }

        Position++;
        return _logits;
    }

    // Doubles the cache, capped at the context length; the bound in BitNetHyperparameters keeps the size within
    // array limits.
    private void Grow()
    {
        _capacity = (int)Math.Min(2L * _capacity, _contextLength);
        for (int b = 0; b < _keys.Length; b++)
        {
            Array.Resize(ref _keys[b], _capacity * _kvWidth);
            Array.Resize(ref _values[b], _capacity * _kvWidth);
        }

        _scores = new float[_capacity];
        _probabilities = new Half[_capacity];
    }

    private void Attention(int blockIndex, BitNetBlock block)
    {
        TransformerMath.RmsNorm(_x, block.AttentionNorm, _p.RmsNormEpsilon, _normed);
        block.Query.Apply(_kernel, _normed, _q, _quantized, _dots);
        block.Key.Apply(_kernel, _normed, _k, _quantized, _dots);
        block.Value.Apply(_kernel, _normed, _v, _quantized, _dots);

        for (int h = 0; h < _p.HeadCount; h++)
        {
            TransformerMath.RopeNeox(_q.AsSpan(h * _headDimension, _headDimension), Position, _p.RopeDimensionCount, _p.RopeFrequencyBase);
        }

        for (int h = 0; h < _p.KeyValueHeadCount; h++)
        {
            TransformerMath.RopeNeox(_k.AsSpan(h * _headDimension, _headDimension), Position, _p.RopeDimensionCount, _p.RopeFrequencyBase);
        }

        Span<Half> keys = _keys[blockIndex];
        Span<Half> values = _values[blockIndex];
        for (int i = 0; i < _kvWidth; i++)
        {
            keys[(Position * _kvWidth) + i] = (Half)_k[i];
            values[(Position * _kvWidth) + i] = (Half)_v[i];
        }

        int length = Position + 1;
        for (int h = 0; h < _p.HeadCount; h++)
        {
            int kvOffset = h / _queriesPerKvHead * _headDimension;
            Span<float> query = _q.AsSpan(h * _headDimension, _headDimension);
            for (int d = 0; d < _headDimension; d++)
            {
                _queryHalf[d] = (Half)query[d];
            }

            Span<float> scores = _scores.AsSpan(0, length);
            for (int j = 0; j < length; j++)
            {
                ReadOnlySpan<Half> key = keys.Slice((j * _kvWidth) + kvOffset, _headDimension);
                float dot = 0;
                for (int d = 0; d < _headDimension; d++)
                {
                    dot += (float)_queryHalf[d] * (float)key[d];
                }

                scores[j] = dot * _attentionScale;
            }

            TransformerMath.Softmax(scores);
            for (int j = 0; j < length; j++)
            {
                _probabilities[j] = (Half)scores[j];
            }

            Span<float> output = _attention.AsSpan(h * _headDimension, _headDimension);
            for (int d = 0; d < _headDimension; d++)
            {
                float sum = 0;
                for (int j = 0; j < length; j++)
                {
                    sum += (float)_probabilities[j] * (float)values[(j * _kvWidth) + kvOffset + d];
                }

                output[d] = sum;
            }
        }

        TransformerMath.RmsNorm(_attention, block.AttentionSubNorm, _p.RmsNormEpsilon, _attentionNormed);
        block.AttentionOutput.Apply(_kernel, _attentionNormed, _projected, _quantized, _dots);
        for (int i = 0; i < _x.Length; i++)
        {
            _x[i] += _projected[i];
        }
    }

    private void FeedForward(BitNetBlock block)
    {
        TransformerMath.RmsNorm(_x, block.FeedForwardNorm, _p.RmsNormEpsilon, _normed);
        block.Gate.Apply(_kernel, _normed, _gate, _quantized, _dots);
        block.Up.Apply(_kernel, _normed, _up, _quantized, _dots);
        for (int i = 0; i < _gate.Length; i++)
        {
            float relu = MathF.Max(_gate[i], 0f);
            _gate[i] = relu * relu * _up[i];
        }

        TransformerMath.RmsNorm(_gate, block.FeedForwardSubNorm, _p.RmsNormEpsilon, _ffnNormed);
        block.Down.Apply(_kernel, _ffnNormed, _projected, _quantized, _dots);
        for (int i = 0; i < _x.Length; i++)
        {
            _x[i] += _projected[i];
        }
    }
}

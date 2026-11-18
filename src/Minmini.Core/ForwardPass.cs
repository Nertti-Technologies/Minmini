using Minmini.Gguf;
using Minmini.Kernels;

namespace Minmini;

/// <summary>
/// The scalar forward pass of one sequence, one token at a time, over a <see cref="KeyValueCache"/> of earlier
/// positions. Not thread-safe: one instance per sequence.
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

    private readonly KeyValueCache _cache;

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
    public ForwardPass(BitNetWeights weights, ITernaryKernel kernel, int? contextLength = null, int initialCapacity = KeyValueCache.DefaultInitialCapacity)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(kernel);
        _weights = weights;
        _kernel = kernel;
        _p = weights.Hyperparameters;
        int length = contextLength ?? _p.ContextLength;
        ArgumentOutOfRangeException.ThrowIfLessThan(length, 1, nameof(contextLength));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(length, _p.ContextLength, nameof(contextLength));
        _headDimension = _p.EmbeddingLength / _p.HeadCount;
        _kvWidth = _headDimension * _p.KeyValueHeadCount;
        _queriesPerKvHead = _p.HeadCount / _p.KeyValueHeadCount;
        _attentionScale = 1f / MathF.Sqrt(_headDimension);

        _cache = new KeyValueCache(_p.BlockCount, _kvWidth, length, initialCapacity);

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
        _scores = new float[_cache.Capacity];
        _probabilities = new Half[_cache.Capacity];
        _queryHalf = new Half[_headDimension];
        _logits = new float[_p.VocabularySize];
        _quantized = new sbyte[Math.Max(e, ff)];
        _dots = new int[Math.Max(e, ff)];
    }

    /// <summary>Number of tokens processed so far; the position of the next token.</summary>
    public int Position => _cache.Length;

    /// <summary>Bytes held by the key/value cache.</summary>
    public long CacheBytes => _cache.AllocatedBytes;

    /// <summary>
    /// Forgets every position from <paramref name="position"/> on, so the next token is processed at that position.
    /// Used to reuse a shared prompt prefix.
    /// </summary>
    public void Rewind(int position) => _cache.Rewind(position);

    /// <summary>
    /// Processes one token at the next position and returns the logits for the token after it. The returned span is
    /// overwritten by the next call.
    /// </summary>
    public ReadOnlySpan<float> Next(int token)
    {
        Process(token);
        TransformerMath.RmsNorm(_x, _weights.OutputNorm, _p.RmsNormEpsilon, _normed);
        int e = _p.EmbeddingLength;
        for (int t = 0; t < _p.VocabularySize; t++)
        {
            _logits[t] = TransformerMath.Dot(_weights.Embedding.AsSpan(t * e, e), _normed);
            if (!float.IsFinite(_logits[t]))
            {
                // Weights are checked to be finite at load, so only values too large for float arithmetic get here.
                throw new GenerationException(
                    GenerationErrorCodes.NonFiniteLogits,
                    $"the model produced a logit that is not a finite number at position {Position}. Its weights are out of range; the file is corrupt or not a supported model. Use the published BitNet b1.58 GGUF file.");
            }
        }

        _cache.Commit();
        return _logits;
    }

    /// <summary>
    /// Processes one token at the next position without computing logits: for prompt tokens whose successor is
    /// already known. The output head is a vocabulary-by-embedding product (128,256 by 2,560 for the official model),
    /// which only the last prompt position needs (P2-R3e).
    /// </summary>
    public void Advance(int token)
    {
        Process(token);
        _cache.Commit();
    }

    // Runs every block for the token at the next position, writing its keys and values into the reserved cache
    // position. The caller commits that position once nothing else can fail, so a failed token leaves the cache as
    // it was.
    private void Process(int token)
    {
        if ((uint)token >= (uint)_p.VocabularySize)
        {
            throw new ArgumentOutOfRangeException(nameof(token), token, $"Token IDs run from 0 to {_p.VocabularySize - 1}.");
        }

        _cache.Reserve();
        if (_scores.Length < _cache.Capacity)
        {
            _scores = new float[_cache.Capacity];
            _probabilities = new Half[_cache.Capacity];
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

        _cache.Write(blockIndex, _k, _v);
        ReadOnlySpan<Half> keys = _cache.Keys(blockIndex);
        ReadOnlySpan<Half> values = _cache.Values(blockIndex);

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

using Minmini.Gguf;
using Minmini.Kernels;

namespace Minmini;

/// <summary>
/// The forward pass of one sequence over a <see cref="KeyValueCache"/> of earlier positions: one token at a time, or a
/// batch of prompt tokens at once (decision 52). Not thread-safe: one instance per sequence. The ternary products, the
/// output head and attention (by token and head, PB-T04) are split by rows across <see cref="RowWorkers"/>; the results do not depend on the thread count
/// (P3-T05) or on the batch size: every float step is per token and in the same order either way.
/// </summary>
/// <remarks>Order of operations: prep notes §8. Half-precision rounding of the cache, of the query and of the
/// attention probabilities follows the reference's x86 path, where the golden data is produced.</remarks>
internal sealed class ForwardPass
{
    private readonly BitNetWeights _weights;
    private readonly ITernaryKernel _kernel;
    private readonly IHalfMatrixKernel _head;
    private readonly BitNetHyperparameters _p;
    private readonly int _headDimension;
    private readonly int _kvWidth;
    private readonly int _queriesPerKvHead;
    private readonly float _attentionScale;

    private readonly KeyValueCache _cache;

    /// <summary>
    /// Most prompt tokens processed together (decision 52): the per-token batch buffers for 16 tokens are 2,945,024
    /// bytes (about 2.9 MB) for the official model, not counting the rope tables and per-token scales. An estimate,
    /// tuned in Phase B (PB-T04).
    /// </summary>
    public const int MaxBatch = 16;

    // Scratch space, sized once for MaxBatch tokens; token t's vector of length n is [t * n, (t + 1) * n).
    private readonly float[] _x, _normed, _q, _k, _v, _attention, _attentionNormed, _projected;
    private readonly float[] _gate, _up, _ffnNormed, _logits;
    private readonly float[] _ropeCos, _ropeSin;
    private readonly sbyte[] _quantized;
    private readonly float[] _scales;
    private int _quantizedInputs;
    private int _tokens;
    private readonly int[] _dots;

    private readonly RowWorkers _workers;
    private readonly LinearJob _linear;
    private readonly LogitsJob _logitsJob;
    private readonly AttentionJob _attentionJob;

    /// <param name="weights">The model.</param>
    /// <param name="kernel">The ternary kernel.</param>
    /// <param name="contextLength">Longest sequence this pass will process, at most the model's context length;
    /// null means the model's.</param>
    /// <param name="initialCapacity">Positions the cache holds before it first grows; tests lower it to exercise
    /// growth.</param>
    /// <param name="workers">Threads for the row-wise products; null means the calling thread only.</param>
    /// <param name="head">The output-head kernel; null selects one for this CPU. Every head kernel gives the same bits.</param>
    public ForwardPass(BitNetWeights weights, ITernaryKernel kernel, int? contextLength = null, int initialCapacity = KeyValueCache.DefaultInitialCapacity, RowWorkers? workers = null, IHalfMatrixKernel? head = null)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(kernel);
        _weights = weights;
        _kernel = kernel;
        _head = head ?? KernelSelector.SelectHead();
        _p = weights.Hyperparameters;
        int length = contextLength ?? _p.ContextLength;
        ArgumentOutOfRangeException.ThrowIfLessThan(length, 1, nameof(contextLength));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(length, _p.ContextLength, nameof(contextLength));
        _headDimension = _p.EmbeddingLength / _p.HeadCount;
        _kvWidth = _headDimension * _p.KeyValueHeadCount;
        _queriesPerKvHead = _p.HeadCount / _p.KeyValueHeadCount;
        _attentionScale = 1f / MathF.Sqrt(_headDimension);

        _cache = new KeyValueCache(_p.BlockCount, _kvWidth, length, initialCapacity);

        int e = _p.EmbeddingLength, ff = _p.FeedForwardLength, n = MaxBatch;
        _x = new float[n * e];
        _normed = new float[n * e];
        _q = new float[n * e];
        _k = new float[n * _kvWidth];
        _v = new float[n * _kvWidth];
        _attention = new float[n * e];
        _attentionNormed = new float[n * e];
        _projected = new float[n * e];
        _gate = new float[n * ff];
        _up = new float[n * ff];
        _ffnNormed = new float[n * ff];
        _ropeCos = new float[n * (_p.RopeDimensionCount / 2)];
        _ropeSin = new float[n * (_p.RopeDimensionCount / 2)];
        _logits = new float[_p.VocabularySize];
        _quantized = new sbyte[n * Math.Max(e, ff)];
        _scales = new float[n];
        _dots = new int[n * Math.Max(e, ff)];

        _workers = workers ?? RowWorkers.Single;
        _linear = new LinearJob(this);
        _logitsJob = new LogitsJob(this);
        _attentionJob = new AttentionJob(this);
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
        Process(new ReadOnlySpan<int>(in token), CancellationToken.None);
        int e = _p.EmbeddingLength;
        TransformerMath.RmsNorm(_x.AsSpan(0, e), _weights.OutputNorm, _p.RmsNormEpsilon, _normed.AsSpan(0, e));
        _workers.Run(_logitsJob, _p.VocabularySize);
        for (int t = 0; t < _p.VocabularySize; t++)
        {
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
    public void Advance(int token) => Advance(new ReadOnlySpan<int>(in token), CancellationToken.None);

    /// <summary>
    /// Processes up to <see cref="MaxBatch"/> tokens at the next positions without computing logits (decision 52).
    /// Leaves exactly the state that advancing them one at a time leaves. Cancellation is checked before each block, so
    /// a cancelled batch stops within one block and leaves the cache as it was.
    /// </summary>
    public void Advance(ReadOnlySpan<int> tokens, CancellationToken cancellationToken)
    {
        Process(tokens, cancellationToken);
        _cache.Commit();
    }

    // Runs every block for the tokens at the next positions, writing their keys and values into the reserved cache
    // positions. The caller commits them once nothing else can fail, so a failed batch leaves the cache as it was.
    private void Process(ReadOnlySpan<int> tokens, CancellationToken cancellationToken)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(tokens.Length, 1, nameof(tokens));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(tokens.Length, MaxBatch, nameof(tokens));
        foreach (int token in tokens)
        {
            if ((uint)token >= (uint)_p.VocabularySize)
            {
                throw new ArgumentOutOfRangeException(nameof(tokens), token, $"Token IDs run from 0 to {_p.VocabularySize - 1}.");
            }
        }

        _tokens = tokens.Length;
        _cache.Reserve(_tokens);

        int e = _p.EmbeddingLength, half = _p.RopeDimensionCount / 2;
        for (int t = 0; t < _tokens; t++)
        {
            ReadOnlySpan<Half> row = _weights.Embedding.AsSpan(tokens[t] * e, e);
            Span<float> x = _x.AsSpan(t * e, e);
            for (int i = 0; i < e; i++)
            {
                x[i] = (float)row[i];
            }

            // The rotary angles depend only on the position: once per token, not per head and block (P1-R3f).
            TransformerMath.RopeAngles(Position + t, _p.RopeDimensionCount, _p.RopeFrequencyBase, _ropeCos.AsSpan(t * half, half), _ropeSin.AsSpan(t * half, half));
        }

        for (int b = 0; b < _weights.Blocks.Count; b++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Attention(b, _weights.Blocks[b]);
            FeedForward(_weights.Blocks[b]);
        }
    }

    private void Attention(int blockIndex, BitNetBlock block)
    {
        int e = _p.EmbeddingLength, half = _p.RopeDimensionCount / 2;
        for (int t = 0; t < _tokens; t++)
        {
            TransformerMath.RmsNorm(_x.AsSpan(t * e, e), block.AttentionNorm, _p.RmsNormEpsilon, _normed.AsSpan(t * e, e));
        }

        // Query, key and value read the same input: it is quantized once (P1-R3f).
        Quantize(block.Query, _normed);
        Linear(block.Query, _q);
        Linear(block.Key, _k);
        Linear(block.Value, _v);

        for (int t = 0; t < _tokens; t++)
        {
            ReadOnlySpan<float> cos = _ropeCos.AsSpan(t * half, half), sin = _ropeSin.AsSpan(t * half, half);
            for (int h = 0; h < _p.HeadCount; h++)
            {
                TransformerMath.RopeNeox(_q.AsSpan((t * e) + (h * _headDimension), _headDimension), cos, sin);
            }

            Span<float> k = _k.AsSpan(t * _kvWidth, _kvWidth);
            for (int h = 0; h < _p.KeyValueHeadCount; h++)
            {
                TransformerMath.RopeNeox(k.Slice(h * _headDimension, _headDimension), cos, sin);
            }

            _cache.Write(blockIndex, t, k, _v.AsSpan(t * _kvWidth, _kvWidth));
        }

        // Every key and value of the batch is written before any token attends, so token t sees positions up to its
        // own, exactly as when tokens come one at a time. Each (token, head) pair is one row for the workers (PB-T04):
        // pairs never combine, so the result does not depend on the thread count.
        _attentionJob.Block = blockIndex;
        _workers.Run(_attentionJob, _tokens * _p.HeadCount, AttentionMinimumRows());
        for (int t = 0; t < _tokens; t++)
        {
            TransformerMath.RmsNorm(_attention.AsSpan(t * e, e), block.AttentionSubNorm, _p.RmsNormEpsilon, _attentionNormed.AsSpan(t * e, e));
        }

        Linear(block.AttentionOutput, _attentionNormed, _projected);
        for (int i = 0; i < _tokens * e; i++)
        {
            _x[i] += _projected[i];
        }
    }

    // Fewest (token, head) rows per chunk, so a chunk carries about as much work as the workers' minimum rows of an
    // embedding-wide ternary product: one row there is EmbeddingLength multiply-adds, one attention row about
    // 2 x length x head dimension (scores, then the value sum). With the defaults, a 20-position generation step stays on
    // one thread below 64 positions, and the last batches of a 466-token prompt split two rows per chunk. An estimate,
    // like DefaultMinimumRows.
    private int AttentionMinimumRows()
    {
        long rowWork = 2L * (Position + _tokens) * _headDimension;
        long minimumWork = (long)_workers.MinimumRows * _p.EmbeddingLength;
        return (int)Math.Clamp((minimumWork + rowWork - 1) / rowWork, 1, int.MaxValue);
    }

    // One token's attention for one head over the first length positions of the cache. Bit for bit the order of the
    // single-threaded version: Half rounding of the query and the probabilities, the score sum over d, and for each output
    // element a sum over j in position order starting from zero. Only the loop nest of the value sum is swapped, so the
    // values are read row by row; each output element still adds the same terms in the same order (PB-T04).
    private void AttendHead(ReadOnlySpan<Half> keys, ReadOnlySpan<Half> values, int t, int h, AttentionScratch scratch)
    {
        int length = Position + t + 1;
        int kvOffset = h / _queriesPerKvHead * _headDimension;
        ReadOnlySpan<float> query = _q.AsSpan((t * _p.EmbeddingLength) + (h * _headDimension), _headDimension);
        Span<float> queryHalf = scratch.Query(_headDimension);
        for (int d = 0; d < _headDimension; d++)
        {
            queryHalf[d] = (float)(Half)query[d];
        }

        Span<float> scores = scratch.Scores(length, _cache.Capacity);
        for (int j = 0; j < length; j++)
        {
            ReadOnlySpan<Half> key = keys.Slice((j * _kvWidth) + kvOffset, _headDimension);
            float dot = 0;
            for (int d = 0; d < _headDimension; d++)
            {
                dot += queryHalf[d] * (float)key[d];
            }

            scores[j] = dot * _attentionScale;
        }

        TransformerMath.Softmax(scores);
        Span<float> output = _attention.AsSpan((t * _p.EmbeddingLength) + (h * _headDimension), _headDimension);
        output.Clear();
        for (int j = 0; j < length; j++)
        {
            float probability = (float)(Half)scores[j];
            ReadOnlySpan<Half> value = values.Slice((j * _kvWidth) + kvOffset, _headDimension);
            for (int d = 0; d < _headDimension; d++)
            {
                output[d] += probability * (float)value[d];
            }
        }
    }

    // Per-thread scratch for AttendHead: a thread runs one chunk at a time, so it never shares its scratch, and every
    // element is written before it is read. The scores grow to the cache's capacity, not to the current length, so a
    // growing sequence allocates only when the cache itself grows (PB review M1). Worst case per thread: the context
    // length in floats, 4 MiB at Minmini.Gguf's cap of 2^20 positions, plus one head's query; held until the thread
    // ends (a worker after RowWorkers.DefaultIdleTimeout idle).
    private sealed class AttentionScratch
    {
        [ThreadStatic]
        private static AttentionScratch? t_current;

        private float[] _query = [];
        private float[] _scores = [];

        public static AttentionScratch Current => t_current ??= new AttentionScratch();

        public Span<float> Query(int length)
        {
            if (_query.Length < length)
            {
                _query = new float[length];
            }

            return _query.AsSpan(0, length);
        }

        public Span<float> Scores(int length, int capacity)
        {
            if (_scores.Length < length)
            {
                _scores = new float[Math.Max(length, capacity)];
            }

            return _scores.AsSpan(0, length);
        }
    }

    private void FeedForward(BitNetBlock block)
    {
        int e = _p.EmbeddingLength, ff = _p.FeedForwardLength;
        for (int t = 0; t < _tokens; t++)
        {
            TransformerMath.RmsNorm(_x.AsSpan(t * e, e), block.FeedForwardNorm, _p.RmsNormEpsilon, _normed.AsSpan(t * e, e));
        }

        // Gate and up read the same input: it is quantized once (P1-R3f).
        Quantize(block.Gate, _normed);
        Linear(block.Gate, _gate);
        Linear(block.Up, _up);
        for (int i = 0; i < _tokens * ff; i++)
        {
            float relu = MathF.Max(_gate[i], 0f);
            _gate[i] = relu * relu * _up[i];
        }

        for (int t = 0; t < _tokens; t++)
        {
            TransformerMath.RmsNorm(_gate.AsSpan(t * ff, ff), block.FeedForwardSubNorm, _p.RmsNormEpsilon, _ffnNormed.AsSpan(t * ff, ff));
        }

        Linear(block.Down, _ffnNormed, _projected);
        for (int i = 0; i < _tokens * e; i++)
        {
            _x[i] += _projected[i];
        }
    }

    // output = W input for each token, rows split across the workers. The inputs are quantized once, here, before the
    // split.
    private void Linear(TernaryLinear weight, float[] input, float[] output)
    {
        Quantize(weight, input);
        Linear(weight, output);
    }

    // Quantizes each token's input into the shared scratch, back to back, with one scale per token. Products that read
    // the same input reuse it.
    private void Quantize(TernaryLinear weight, float[] input)
    {
        int n = weight.Inputs;
        _quantizedInputs = n;
        for (int t = 0; t < _tokens; t++)
        {
            _scales[t] = weight.Quantize(input.AsSpan(t * n, n), _quantized.AsSpan(t * n, n));
        }
    }

    // output = W q for the inputs last quantized, which must have this weight's input length. BitNetTensorLayout
    // guarantees that for the products sharing an input; the check makes a layout change fail loudly rather than read
    // stale or partial int8 values (P3 code review C-5).
    private void Linear(TernaryLinear weight, float[] output)
    {
        if (weight.Inputs != _quantizedInputs)
        {
            throw new InvalidOperationException($"A product of {weight.Inputs} inputs reused an input quantized for {_quantizedInputs}.");
        }

        _linear.Weight = weight;
        _linear.Output = output;
        _workers.Run(_linear, weight.Outputs);
    }

    private sealed class LinearJob(ForwardPass pass) : RowJob
    {
        public TernaryLinear Weight { get; set; } = null!;

        public float[] Output { get; set; } = null!;

        protected override void Run(int start, int end) =>
            Weight.ApplyRowsBatch(pass._kernel, pass._quantized.AsSpan(0, pass._tokens * Weight.Inputs), pass._scales.AsSpan(0, pass._tokens), pass._tokens, start, end, Output, pass._dots);
    }

    // Attention rows: row r is token r / HeadCount, head r % HeadCount, of the current batch.
    private sealed class AttentionJob(ForwardPass pass) : RowJob
    {
        public int Block { get; set; }

        protected override void Run(int start, int end)
        {
            ReadOnlySpan<Half> keys = pass._cache.Keys(Block);
            ReadOnlySpan<Half> values = pass._cache.Values(Block);
            AttentionScratch scratch = AttentionScratch.Current;
            int heads = pass._p.HeadCount;
            for (int row = start; row < end; row++)
            {
                pass.AttendHead(keys, values, row / heads, row % heads, scratch);
            }
        }
    }

    // The output head: one dot product of the normed state with each token's embedding row.
    private sealed class LogitsJob(ForwardPass pass) : RowJob
    {
        protected override void Run(int start, int end)
        {
            int e = pass._p.EmbeddingLength;
            // Checked: vocabulary x embedding fits an int only because Minmini.Gguf caps tensors at Array.MaxLength
            // (P3 review S2-2); a wrapped offset would read the wrong rows.
            pass._head.MultiplyRows(pass._weights.Embedding.AsSpan(checked(start * e), checked((end - start) * e)), pass._normed.AsSpan(0, e), pass._logits.AsSpan(start, end - start));
        }
    }
}

namespace Minmini.Core;

/// <summary>Picks the next token from the model's logits.</summary>
internal interface ISampler
{
    /// <summary>Returns the next token ID.</summary>
    /// <param name="logits">One score per vocabulary entry; not modified.</param>
    /// <param name="history">Text tokens so far (prompt and output, without control tokens), oldest first, for the repetition penalty.</param>
    /// <exception cref="GenerationException">MN4003 when a logit is not a finite number.</exception>
    int Sample(ReadOnlySpan<float> logits, ReadOnlySpan<int> history);
}

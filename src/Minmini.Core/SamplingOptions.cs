namespace Minmini.Core;

/// <summary>
/// How the next token is chosen. The defaults are conventional settings for chat (temperature 0.8, top-k 40, top-p
/// 0.95, no repetition penalty); <see cref="Greedy"/> always picks the most likely token.
/// </summary>
public sealed record SamplingOptions
{
    /// <summary>Always the most likely token; deterministic without a seed.</summary>
    public static SamplingOptions Greedy { get; } = new() { Temperature = 0f };

    /// <summary>Softmax temperature; 0 means greedy. Finite, 0 or more.</summary>
    public float Temperature { get; init; } = 0.8f;

    /// <summary>Keep only the k most likely tokens; 0 turns the filter off.</summary>
    public int TopK { get; init; } = 40;

    /// <summary>Keep the most likely tokens whose probabilities first reach this total; 1 turns the filter off.</summary>
    public float TopP { get; init; } = 0.95f;

    /// <summary>
    /// Divides positive logits and multiplies negative ones of recent tokens; 1 turns it off. Only text tokens count:
    /// control tokens in the prompt, such as earlier end-of-turn markers, are not penalised, so replies still end.
    /// </summary>
    public float RepetitionPenalty { get; init; } = 1f;

    /// <summary>How many of the most recent text tokens the repetition penalty looks at.</summary>
    public int RepetitionWindow { get; init; } = 64;

    /// <summary>Seed for reproducible sampling; null draws one at random.</summary>
    public ulong? Seed { get; init; }

    /// <summary>Throws MN4001 if an option is outside its range.</summary>
    public void Validate()
    {
        Require(float.IsFinite(Temperature) && Temperature >= 0f, nameof(Temperature), "a finite number, 0 or more");
        Require(TopK >= 0, nameof(TopK), "0 or more");
        Require(TopP > 0f && TopP <= 1f, nameof(TopP), "above 0 and at most 1");
        Require(float.IsFinite(RepetitionPenalty) && RepetitionPenalty > 0f, nameof(RepetitionPenalty), "a finite number above 0");
        Require(RepetitionWindow >= 0, nameof(RepetitionWindow), "0 or more");
    }

    private static void Require(bool condition, string name, string rule)
    {
        if (!condition)
        {
            throw new GenerationException(GenerationErrorCodes.InvalidOptions, $"sampling option {name} must be {rule}.");
        }
    }
}

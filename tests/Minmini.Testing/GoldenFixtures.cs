using System.Buffers.Binary;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Minmini.Testing;

/// <summary>One prompt's golden data from the reference implementation.</summary>
/// <param name="Id">Prompt identifier, also its folder name.</param>
/// <param name="Tokens">Prompt token IDs as the reference tokenized them.</param>
/// <param name="Logits">Reference logits at the last prompt position, or null when the capture skipped them.</param>
/// <param name="GreedyTokens">The reference's greedy continuation.</param>
public sealed record GoldenPrompt(string Id, int[] Tokens, float[]? Logits, int[] GreedyTokens);

/// <summary>
/// Golden data captured on the reference machine (P0-T07), kept outside the repository (decision 11). The folder
/// named by <see cref="EnvironmentVariable"/> holds <c>reference/</c> (manifest and one folder per prompt) and
/// <c>models/</c> (the pinned model file). Tests that need it are skipped, visibly, when the variable is unset; a
/// skipped parity test never counts as a pass at a gate.
/// </summary>
public sealed partial class GoldenFixtures
{
    public const string EnvironmentVariable = "MINMINI_FIXTURES";
    public const string ModelFileName = "ggml-model-i2_s.gguf";

    private readonly string _reference;

    public GoldenFixtures(string root)
    {
        Root = Path.GetFullPath(root);
        _reference = Path.Combine(Root, "reference");
        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllText(Path.Combine(_reference, "manifest.json")));
        JsonElement manifestRoot = manifest.RootElement;
        ExpectedModelSha256 = manifestRoot.GetProperty("model").GetProperty("sha256").GetString()
            ?? throw new InvalidDataException("manifest.json has no model.sha256.");
        PromptIds = [.. manifestRoot.GetProperty("prompts").EnumerateArray().Select(p => p.GetString() ?? string.Empty)];
        if (PromptIds.Count == 0)
        {
            // An empty capture would make every parity test pass vacuously.
            throw new InvalidDataException("manifest.json lists no prompts.");
        }
        foreach (string id in PromptIds)
        {
            // IDs become folder names; the capture script enforces the same rule.
            if (!PromptId().IsMatch(id))
            {
                throw new InvalidDataException($"manifest.json lists an invalid prompt ID: {id}");
            }
        }
    }

    public string Root { get; }

    public string ModelPath => Path.Combine(Root, "models", ModelFileName);

    public string ExpectedModelSha256 { get; }

    public IReadOnlyList<string> PromptIds { get; }

    /// <summary>The fixtures named by the environment variable, or null when it is unset.</summary>
    public static GoldenFixtures? FromEnvironment()
    {
        string? root = Environment.GetEnvironmentVariable(EnvironmentVariable);
        return string.IsNullOrWhiteSpace(root) ? null : new GoldenFixtures(root);
    }

    public GoldenPrompt Load(string id)
    {
        if (!PromptIds.Contains(id))
        {
            throw new ArgumentException($"Prompt {id} is not in the manifest.", nameof(id));
        }

        string folder = Path.Combine(_reference, id);
        int[] tokens = JsonSerializer.Deserialize<int[]>(File.ReadAllText(Path.Combine(folder, "tokens.json")))
            ?? throw new InvalidDataException($"{id}/tokens.json is empty.");
        if (tokens.Length == 0)
        {
            throw new InvalidDataException($"{id}/tokens.json has no tokens.");
        }

        string logitsPath = Path.Combine(folder, "logits.f32");
        float[]? logits = null;
        if (File.Exists(logitsPath))
        {
            byte[] bytes = File.ReadAllBytes(logitsPath);
            if (bytes.Length % 4 != 0)
            {
                throw new InvalidDataException($"{id}/logits.f32 is {bytes.Length} bytes, not whole float32 values.");
            }

            logits = new float[bytes.Length / 4];
            for (int i = 0; i < logits.Length; i++)
            {
                logits[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * 4));
            }
        }

        using JsonDocument greedy = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "greedy.json")));
        int[] greedyTokens = [.. greedy.RootElement.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32())];
        if (greedyTokens.Length == 0)
        {
            throw new InvalidDataException($"{id}/greedy.json has no tokens.");
        }
        return new GoldenPrompt(id, tokens, logits, greedyTokens);
    }

    [GeneratedRegex("^[a-z0-9][a-z0-9-]{0,63}$")]
    private static partial Regex PromptId();
}

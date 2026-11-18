using System.Text.Json;
using Minmini.Gguf;
using Minmini.Testing;
using Xunit;

namespace Minmini.Tokenizer.Tests;

/// <summary>
/// P2-T01 exit check: on the tokenizer corpus, Minmini's token IDs equal the official tokenizer's. The corpus and its
/// expected IDs derive from the model's vocabulary, so they live outside the repository (decision 11), under
/// <c>$MINMINI_FIXTURES/tokenizer/</c> (made by the private P2-T01 script). Skipped, visibly, without them.
/// </summary>
public sealed class CorpusParityTests
{
    [Fact]
    public void Every_corpus_line_encodes_to_the_official_ids_and_decodes_back()
    {
        string? root = Environment.GetEnvironmentVariable(GoldenFixtures.EnvironmentVariable);
        if (string.IsNullOrWhiteSpace(root))
        {
            Assert.Skip($"Tokenizer corpus not present: set {GoldenFixtures.EnvironmentVariable}. A skip is not a pass at a gate.");
        }

        string corpus = Path.Combine(root, "tokenizer", "corpus.jsonl");
        Assert.True(File.Exists(corpus), $"{corpus} is missing; run the P2-T01 corpus script.");

        BpeTokenizer tokenizer;
        using (IModelFile model = ModelFile.Open(Path.Combine(root, "models", GoldenFixtures.ModelFileName)))
        {
            tokenizer = BpeTokenizer.FromModel(model, PreTokenizer.Llama3);
        }

        var failures = new List<string>();
        int lines = 0;
        foreach (string line in File.ReadLines(corpus))
        {
            using JsonDocument entry = JsonDocument.Parse(line);
            string text = entry.RootElement.GetProperty("text").GetString() ?? string.Empty;
            int[] expected = [.. entry.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32())];
            int[] actual = [.. tokenizer.Encode(text)];
            if (!actual.SequenceEqual(expected))
            {
                failures.Add($"line {lines + 1}: expected [{string.Join(" ", expected)}], got [{string.Join(" ", actual)}] for {JsonSerializer.Serialize(text)}");
            }
            else if (tokenizer.Decode(actual) != text)
            {
                failures.Add($"line {lines + 1}: does not decode back to its text");
            }

            lines++;
        }

        Assert.True(lines > 0, "The corpus is empty.");
        Assert.True(failures.Count == 0, $"{failures.Count} of {lines} lines differ:\n{string.Join("\n", failures.Take(20))}");
    }
}

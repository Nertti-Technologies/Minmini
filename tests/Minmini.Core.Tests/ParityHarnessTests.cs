using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using Minmini.Gguf;
using Minmini.Kernels;
using Minmini.Testing;
using Xunit;

namespace Minmini.Core.Tests;

/// <summary>
/// Exercises the parity harness on a synthetic fixture folder in the reference capture's layout, with the tiny model
/// standing in for the real one, so the harness is known to work before the real golden data exists.
/// </summary>
public sealed class ParityHarnessTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"minmini-fixtures-{Guid.NewGuid():N}");

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private GoldenFixtures Write(Func<int, int> referenceFirstToken)
    {
        Directory.CreateDirectory(Path.Combine(_root, "models"));
        byte[] model = GgufBuilder.TinyBitNet().Build();
        File.WriteAllBytes(Path.Combine(_root, "models", GoldenFixtures.ModelFileName), model);

        string modelPath = Path.Combine(_root, "models", GoldenFixtures.ModelFileName);
        BitNetWeights weights;
        using (IModelFile file = ModelFile.Open(modelPath))
        {
            weights = BitNetWeights.Load(file);
        }

        string[] ids = ["p01-short", "p02-longer"];
        int[][] prompts = [[1, 5], [3, 1, 4, 1, 5]];
        for (int i = 0; i < ids.Length; i++)
        {
            string folder = Path.Combine(_root, "reference", ids[i]);
            Directory.CreateDirectory(folder);
            var pass = new ForwardPass(weights, new ScalarTernaryKernel());
            float[] logits = [];
            foreach (int token in prompts[i])
            {
                logits = pass.Next(token).ToArray();
            }

            byte[] raw = new byte[logits.Length * 4];
            for (int v = 0; v < logits.Length; v++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(v * 4), logits[v]);
            }

            File.WriteAllText(Path.Combine(folder, "tokens.json"), JsonSerializer.Serialize(prompts[i]));
            File.WriteAllBytes(Path.Combine(folder, "logits.f32"), raw);
            int first = referenceFirstToken(FirstTokenParityTests.ArgMax(logits));
            File.WriteAllText(Path.Combine(folder, "greedy.json"), JsonSerializer.Serialize(new { tokens = new[] { first, 0 } }));
        }

        File.WriteAllText(Path.Combine(_root, "reference", "manifest.json"), JsonSerializer.Serialize(new
        {
            model = new { sha256 = Convert.ToHexStringLower(SHA256.HashData(model)) },
            prompts = ids,
        }));
        return new GoldenFixtures(_root);
    }

    [Fact]
    public void Matching_first_tokens_pass_and_are_reported()
    {
        (string report, IReadOnlyList<string> mismatches) = FirstTokenParityTests.Compare(Write(argmax => argmax));
        Assert.Empty(mismatches);
        Assert.Contains("p02-longer: 5 tokens", report, StringComparison.Ordinal);
        Assert.Contains("cosine 1.000000", report, StringComparison.Ordinal);
    }

    [Fact]
    public void A_different_first_token_is_a_mismatch()
    {
        (_, IReadOnlyList<string> mismatches) = FirstTokenParityTests.Compare(Write(argmax => (argmax + 1) % 8));
        Assert.Equal(["p01-short", "p02-longer"], mismatches);
    }

    [Fact]
    public void A_model_that_is_not_the_captured_one_is_refused()
    {
        GoldenFixtures fixtures = Write(argmax => argmax);
        File.WriteAllBytes(fixtures.ModelPath, GgufBuilder.TinyBitNet(seed: 2).Build());
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => FirstTokenParityTests.Compare(fixtures));
        Assert.Contains("SHA-256", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void A_capture_with_no_prompts_is_refused()
    {
        Directory.CreateDirectory(Path.Combine(_root, "reference"));
        File.WriteAllText(Path.Combine(_root, "reference", "manifest.json"), """{"model":{"sha256":"x"},"prompts":[]}""");
        Assert.Throws<InvalidDataException>(() => new GoldenFixtures(_root));
    }

    [Fact]
    public void A_prompt_with_no_greedy_tokens_is_refused()
    {
        GoldenFixtures fixtures = Write(argmax => argmax);
        File.WriteAllText(Path.Combine(_root, "reference", "p01-short", "greedy.json"), """{"tokens":[]}""");
        Assert.Throws<InvalidDataException>(() => fixtures.Load("p01-short"));
    }

    [Fact]
    public void Prompt_ids_that_are_not_safe_folder_names_are_refused()
    {
        Directory.CreateDirectory(Path.Combine(_root, "reference"));
        File.WriteAllText(Path.Combine(_root, "reference", "manifest.json"), """{"model":{"sha256":"x"},"prompts":["../escape"]}""");
        Assert.Throws<InvalidDataException>(() => new GoldenFixtures(_root));
    }
}

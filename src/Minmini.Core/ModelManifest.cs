using Minmini.Tokenizer;

namespace Minmini.Core;

/// <summary>One supported model file, identified by the SHA-256 of its bytes.</summary>
/// <param name="Name">Display name.</param>
/// <param name="Sha256">Lower-case hex SHA-256 of the GGUF file.</param>
/// <param name="PreTokenizer">Text-splitting rule, which the official file does not name (decision 18).</param>
/// <param name="ChatFormat">Chat format; the template text inside the file is not used (decision 24).</param>
/// <param name="Length">The file's length in bytes, checked before its weights are read.</param>
/// <param name="Repository">Model hub repository it is downloaded from; null if it cannot be downloaded.</param>
/// <param name="Revision">Commit of that repository the file is pinned to.</param>
/// <param name="FileName">The file's name in that repository.</param>
internal sealed record ModelManifestEntry(
    string Name, string Sha256, PreTokenizer PreTokenizer, ChatFormat ChatFormat, long Length,
    string? Repository = null, string? Revision = null, string? FileName = null);

/// <summary>The models Minmini knows (ADR-004). A file not listed here is refused when it would need an entry.</summary>
internal sealed class ModelManifest(IReadOnlyList<ModelManifestEntry> entries)
{
    /// <summary>
    /// The shipped manifest: the official BitNet b1.58 2B4T GGUF, from microsoft/bitnet-b1.58-2B-4T-gguf at revision
    /// a1f2f1c765812aa8af3f6eda4a313707064bba15 (SHA-256 and length measured 18 Nov 2026).
    /// </summary>
    public static ModelManifest Shipped { get; } = new(
    [
        new("BitNet b1.58 2B4T", "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162", PreTokenizer.Llama3, ChatFormat.BitNetB158, 1_187_801_280,
            "microsoft/bitnet-b1.58-2B-4T-gguf", "a1f2f1c765812aa8af3f6eda4a313707064bba15", "ggml-model-i2_s.gguf"),
    ]);

    public bool HasLength(long length) => entries.Any(e => e.Length == length);

    public ModelManifestEntry? FindRepository(string repository) =>
        entries.FirstOrDefault(e => string.Equals(e.Repository, repository, StringComparison.OrdinalIgnoreCase));

    public ModelManifestEntry? Find(string sha256) =>
        entries.FirstOrDefault(e => string.Equals(e.Sha256, sha256, StringComparison.OrdinalIgnoreCase));
}

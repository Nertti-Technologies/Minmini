namespace Minmini.Core;

/// <summary>
/// Where a model comes from: a local file, which never touches the network, or a repository on the model hub, which
/// is downloaded once into the per-user cache and checked against the shipped manifest (ADR-004).
/// </summary>
public sealed class ModelSource
{
    private ModelSource(string? path, string? repository)
    {
        FilePath = path;
        Repository = repository;
    }

    /// <summary>The local file, or null for a hub model.</summary>
    internal string? FilePath { get; }

    /// <summary>The hub repository, or null for a local file.</summary>
    internal string? Repository { get; }

    /// <summary>A GGUF file on disk. Loading it needs no network access.</summary>
    public static ModelSource FromFile(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        return new ModelSource(path, null);
    }

    /// <summary>
    /// A model hub repository, for example <c>microsoft/bitnet-b1.58-2B-4T-gguf</c>. Only repositories named in the
    /// shipped manifest are accepted (MN5001); the file and revision downloaded come from the manifest, not from here.
    /// </summary>
    public static ModelSource FromHub(string repository)
    {
        ArgumentException.ThrowIfNullOrEmpty(repository);
        return new ModelSource(null, repository);
    }

    /// <summary>Names the repository, but never a local path, which may contain a user name.</summary>
    public override string ToString() => Repository is null ? "ModelSource { file }" : $"ModelSource {{ hub {Repository} }}";
}

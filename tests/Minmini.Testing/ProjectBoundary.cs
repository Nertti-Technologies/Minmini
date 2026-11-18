using System.Reflection;
using System.Security;
using System.Text.Json;

namespace Minmini.Testing;

/// <summary>
/// Checks one source project against the dependency rules in ADR-002: which Minmini projects it may
/// reference, which packages it may use, and whether it may contain unsafe code or hardware intrinsics.
/// </summary>
/// <remarks>
/// The checks read what the build resolved, not the project file, so a reference or setting that arrives
/// through Directory.Build.props, Directory.Packages.props or an import is caught as well.
/// </remarks>
public sealed class ProjectBoundary
{
    private const string SolutionFileName = "Minmini.slnx";

    // Source text that marks hardware-intrinsics use. ADR-002 confines it to Minmini.Kernels.
    private const string IntrinsicsNamespace = "System.Runtime.Intrinsics";

    private readonly string _projectName;
    private readonly HashSet<string> _allowedProjects;
    private readonly HashSet<string> _allowedPackages;
    private readonly bool _allowsUnsafe;

    /// <param name="projectName">Source project name, for example <c>Minmini.Core</c>.</param>
    /// <param name="allowedProjects">Minmini projects it may reference.</param>
    /// <param name="allowedPackages">Every package that may appear in its restored graph, direct or transitive.</param>
    /// <param name="allowsUnsafe">Whether it may contain unsafe code and hardware intrinsics.</param>
    public ProjectBoundary(
        string projectName,
        IEnumerable<string> allowedProjects,
        IEnumerable<string> allowedPackages,
        bool allowsUnsafe)
    {
        _projectName = projectName;
        _allowedProjects = new HashSet<string>(allowedProjects, StringComparer.OrdinalIgnoreCase);
        _allowedPackages = new HashSet<string>(allowedPackages, StringComparer.OrdinalIgnoreCase);
        _allowsUnsafe = allowsUnsafe;
    }

    /// <summary>Checks the project's restored dependency graph (obj/project.assets.json).</summary>
    public IReadOnlyList<string> CheckRestoredGraph()
    {
        string path = Path.Combine(ProjectDirectory(), "obj", "project.assets.json");
        if (!File.Exists(path))
        {
            return [$"{_projectName} has no {path}; restore the solution before running the tests."];
        }

        return CheckRestoredGraph(File.ReadAllText(path));
    }

    /// <summary>
    /// Returns every rule the restored graph breaks: direct project references outside the allowed set,
    /// and any package, direct or transitive, outside the allowed set.
    /// </summary>
    public IReadOnlyList<string> CheckRestoredGraph(string assetsJson)
    {
        using JsonDocument assets = JsonDocument.Parse(assetsJson);
        JsonElement root = assets.RootElement;
        var violations = new SortedSet<string>(StringComparer.Ordinal);

        foreach (JsonProperty framework in root.GetProperty("project").GetProperty("restore")
                     .GetProperty("frameworks").EnumerateObject())
        {
            if (!framework.Value.TryGetProperty("projectReferences", out JsonElement references))
            {
                continue;
            }

            foreach (JsonProperty reference in references.EnumerateObject())
            {
                string name = Path.GetFileNameWithoutExtension(reference.Name.Replace('\\', '/'));
                if (!_allowedProjects.Contains(name))
                {
                    violations.Add($"{_projectName} references project {name}, which ADR-002 does not allow.");
                }
            }
        }

        foreach (JsonProperty library in root.GetProperty("libraries").EnumerateObject())
        {
            if (library.Value.GetProperty("type").GetString() != "package")
            {
                continue;
            }

            string name = library.Name.Split('/')[0];
            if (!_allowedPackages.Contains(name))
            {
                violations.Add($"{_projectName} depends on package {name}, which ADR-002 does not allow.");
            }
        }

        return [.. violations];
    }

    /// <summary>
    /// Returns a violation if the compiled assembly contains unsafe code but may not. The compiler marks
    /// every module built with unsafe code enabled with <see cref="UnverifiableCodeAttribute"/>.
    /// </summary>
    public IReadOnlyList<string> CheckUnsafeCode(Assembly assembly)
    {
        ArgumentNullException.ThrowIfNull(assembly);
        bool unverifiable = assembly.Modules.Any(m => m.IsDefined(typeof(UnverifiableCodeAttribute), inherit: false));
        return unverifiable && !_allowsUnsafe
            ? [$"{_projectName} is compiled with unsafe code, which ADR-002 allows only in Minmini.Kernels."]
            : [];
    }

    /// <summary>Checks every C# file in the project folder for hardware intrinsics.</summary>
    public IReadOnlyList<string> CheckSourceFiles()
    {
        string directory = ProjectDirectory();
        string[] excluded = [Path.Combine(directory, "obj"), Path.Combine(directory, "bin")];
        return CheckSourceFiles(
            Directory.EnumerateFiles(directory, "*.cs", SearchOption.AllDirectories)
                .Where(f => !excluded.Any(e => f.StartsWith(e + Path.DirectorySeparatorChar, StringComparison.Ordinal)))
                .Select(f => (Path.GetRelativePath(directory, f), File.ReadAllText(f))));
    }

    /// <summary>Returns a violation for each source file that uses hardware intrinsics but may not.</summary>
    public IReadOnlyList<string> CheckSourceFiles(IEnumerable<(string Path, string Text)> files)
    {
        ArgumentNullException.ThrowIfNull(files);
        if (_allowsUnsafe)
        {
            return [];
        }

        return files
            .Where(f => f.Text.Contains(IntrinsicsNamespace, StringComparison.Ordinal))
            .Select(f => $"{_projectName} uses hardware intrinsics in {f.Path}, which ADR-002 allows only in Minmini.Kernels.")
            .ToList();
    }

    /// <summary>
    /// Returns every Minmini assembly the compiled project references but may not. This catches what the
    /// project file cannot show: types actually used through a transitive reference.
    /// </summary>
    public IReadOnlyList<string> CheckCompiledReferences(Assembly assembly)
    {
        ArgumentNullException.ThrowIfNull(assembly);
        return assembly.GetReferencedAssemblies()
            .Select(a => a.Name ?? string.Empty)
            .Where(n => n.StartsWith("Minmini", StringComparison.OrdinalIgnoreCase) && !_allowedProjects.Contains(n))
            .Select(n => $"{_projectName} uses types from {n}, which ADR-002 does not allow.")
            .ToList();
    }

    private string ProjectDirectory() => Path.Combine(FindRepositoryRoot(), "src", _projectName);

    private static string FindRepositoryRoot()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, SolutionFileName)))
            {
                return dir.FullName;
            }
        }

        throw new InvalidOperationException(
            $"Could not find {SolutionFileName} above {AppContext.BaseDirectory}.");
    }
}

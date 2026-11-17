using System.Reflection;
using System.Xml.Linq;

namespace Minmini.Testing;

/// <summary>
/// Checks one source project against the dependency rules in ADR-002: which Minmini projects it may
/// reference, which packages it may use, and whether it may contain unsafe code.
/// </summary>
public sealed class ProjectBoundary
{
    private const string SolutionFileName = "Minmini.slnx";

    private readonly string _projectName;
    private readonly HashSet<string> _allowedProjects;
    private readonly HashSet<string> _allowedPackages;
    private readonly bool _allowsUnsafe;

    public ProjectBoundary(
        string projectName,
        IEnumerable<string> allowedProjects,
        IEnumerable<string> allowedPackages,
        bool allowsUnsafe)
    {
        _projectName = projectName;
        _allowedProjects = new HashSet<string>(allowedProjects, StringComparer.Ordinal);
        _allowedPackages = new HashSet<string>(allowedPackages, StringComparer.OrdinalIgnoreCase);
        _allowsUnsafe = allowsUnsafe;
    }

    /// <summary>Returns every rule the project file breaks; empty when it complies.</summary>
    public IReadOnlyList<string> CheckProjectFile()
    {
        string path = Path.Combine(FindRepositoryRoot(), "src", _projectName, _projectName + ".csproj");
        XDocument project = XDocument.Load(path);
        var violations = new List<string>();

        foreach (XElement reference in project.Descendants("ProjectReference"))
        {
            string name = Path.GetFileNameWithoutExtension(
                ((string?)reference.Attribute("Include") ?? string.Empty).Replace('\\', '/'));
            if (!_allowedProjects.Contains(name))
            {
                violations.Add($"{_projectName} references project {name}, which ADR-002 does not allow.");
            }
        }

        foreach (XElement reference in project.Descendants("PackageReference"))
        {
            string name = (string?)reference.Attribute("Include") ?? string.Empty;
            if (!_allowedPackages.Contains(name))
            {
                violations.Add($"{_projectName} references package {name}, which ADR-002 does not allow.");
            }
        }

        bool enablesUnsafe = project.Descendants("AllowUnsafeBlocks")
            .Any(e => string.Equals(e.Value.Trim(), "true", StringComparison.OrdinalIgnoreCase));
        if (enablesUnsafe && !_allowsUnsafe)
        {
            violations.Add($"{_projectName} enables unsafe code, which ADR-002 allows only in Minmini.Kernels.");
        }

        return violations;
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
            .Where(n => n.StartsWith("Minmini", StringComparison.Ordinal) && !_allowedProjects.Contains(n))
            .Select(n => $"{_projectName} uses types from {n}, which ADR-002 does not allow.")
            .ToList();
    }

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

#:property TargetFrameworks=net11.0
#:property PublishAot=false

// Generates THIRD-PARTY-NOTICES.txt from what the shipped projects actually contain, and enforces the
// licence policy while doing so.
//
//   dotnet run build/notices.cs             regenerate the file
//   dotnet run build/notices.cs -- --check  fail if the committed file differs from a fresh generation
//
// Inputs, all under build/third-party/:
//   manifest.json   material that is not a NuGet package (ported code, vendored files, data)
//   licences/*.txt  standard SPDX texts, used when a component names a licence but ships no text
// NuGet packages, direct and transitive, are read from every project under src/.
//
// Exit codes: 0 success, 1 policy violation or stale file, 2 environment or input error.

using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Xml.Linq;

const string OutputFileName = "THIRD-PARTY-NOTICES.txt";

// Licences that may ship without asking first. Anything else, including every copyleft, share-alike,
// non-commercial or no-derivatives licence, stops the build until the owner decides.
string[] allowedLicences = ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "0BSD", "MIT-0", "Unlicense", "CC0-1.0"];

using var cancellation = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cancellation.Cancel(); };

try
{
    string[] unknown = [.. args.Where(a => a != "--check")];
    if (unknown.Length > 0)
    {
        Console.Error.WriteLine($"error: unknown argument(s): {string.Join(' ', unknown)}. Usage: dotnet run build/notices.cs [-- --check]");
        return 2;
    }

    bool check = args.Contains("--check");
    string root = FindRepositoryRoot();
    string thirdParty = Path.Combine(root, "build", "third-party");
    Manifest manifest = Manifest.Load(Path.Combine(thirdParty, "manifest.json"));
    var texts = new LicenceTexts(Path.Combine(thirdParty, "licences"));

    var notices = new List<Notice>();
    var problems = new List<string>();

    foreach (ManifestComponent c in manifest.Components)
    {
        notices.Add(c.ToNotice(root, texts, allowedLicences, problems));
    }

    string packagesRoot = await GlobalPackagesFolderAsync(cancellation.Token);
    foreach (PackageId package in await ShippedPackagesAsync(root, cancellation.Token))
    {
        notices.Add(PackageNotice(package, packagesRoot, manifest, texts, allowedLicences, problems));
    }

    if (problems.Count > 0)
    {
        foreach (string p in problems)
        {
            Console.Error.WriteLine($"error: {p}");
        }
        return 1;
    }

    string generated = Render(notices.OrderBy(n => n.Name, StringComparer.OrdinalIgnoreCase).ToList());
    string outputPath = Path.Combine(root, OutputFileName);

    if (check)
    {
        string committed = File.Exists(outputPath) ? Normalise(await File.ReadAllTextAsync(outputPath, cancellation.Token)) : string.Empty;
        if (committed != generated)
        {
            Console.Error.WriteLine($"error: {OutputFileName} is out of date. Run 'dotnet run build/notices.cs' and commit the result.");
            return 1;
        }
        Console.WriteLine($"{OutputFileName} is up to date ({notices.Count} component(s)).");
        return 0;
    }

    await File.WriteAllTextAsync(outputPath, generated, new UTF8Encoding(false), cancellation.Token);
    Console.WriteLine($"Wrote {OutputFileName} ({notices.Count} component(s)).");
    return 0;
}
catch (NoticesInputException ex)
{
    Console.Error.WriteLine($"error: {ex.Message}");
    return 2;
}
catch (OperationCanceledException)
{
    Console.Error.WriteLine("error: cancelled");
    return 2;
}

static string FindRepositoryRoot()
{
    for (DirectoryInfo? dir = new(Directory.GetCurrentDirectory()); dir is not null; dir = dir.Parent)
    {
        if (File.Exists(Path.Combine(dir.FullName, "Minmini.slnx")))
        {
            return dir.FullName;
        }
    }
    throw new NoticesInputException("Run this from inside the repository: Minmini.slnx was not found.");
}

static async Task<string> RunDotnetAsync(string arguments, string workingDirectory, CancellationToken cancellationToken)
{
    var start = new ProcessStartInfo("dotnet", arguments)
    {
        WorkingDirectory = workingDirectory,
        RedirectStandardOutput = true,
        RedirectStandardError = true,
    };
    using Process process = Process.Start(start) ?? throw new NoticesInputException($"Could not start 'dotnet {arguments}'.");
    Task<string> output = process.StandardOutput.ReadToEndAsync(cancellationToken);
    Task<string> error = process.StandardError.ReadToEndAsync(cancellationToken);
    await process.WaitForExitAsync(cancellationToken);
    if (process.ExitCode != 0)
    {
        throw new NoticesInputException($"'dotnet {arguments}' failed with exit code {process.ExitCode}: {(await error).Trim()}");
    }
    return await output;
}

static async Task<string> GlobalPackagesFolderAsync(CancellationToken cancellationToken)
{
    string output = await RunDotnetAsync("nuget locals global-packages --list", Directory.GetCurrentDirectory(), cancellationToken);
    Match m = Regex.Match(output, @"global-packages:\s*(.+)");
    return m.Success ? m.Groups[1].Value.Trim() : throw new NoticesInputException("Could not find the NuGet global packages folder.");
}

// Every package, direct or transitive, of every project under src/ and every target framework.
static async Task<IReadOnlyList<PackageId>> ShippedPackagesAsync(string root, CancellationToken cancellationToken)
{
    var found = new SortedSet<PackageId>();
    foreach (string project in Directory.GetFiles(Path.Combine(root, "src"), "*.csproj", SearchOption.AllDirectories).Order(StringComparer.Ordinal))
    {
        string json = await RunDotnetAsync($"package list --project \"{project}\" --include-transitive --format json", root, cancellationToken);
        using JsonDocument doc = JsonDocument.Parse(json);
        foreach (JsonElement p in doc.RootElement.GetProperty("projects").EnumerateArray())
        {
            if (!p.TryGetProperty("frameworks", out JsonElement frameworks))
            {
                continue;
            }
            foreach (JsonElement f in frameworks.EnumerateArray())
            {
                foreach (string kind in new[] { "topLevelPackages", "transitivePackages" })
                {
                    if (f.TryGetProperty(kind, out JsonElement list))
                    {
                        foreach (JsonElement pkg in list.EnumerateArray())
                        {
                            found.Add(new PackageId(pkg.GetProperty("id").GetString()!, pkg.GetProperty("resolvedVersion").GetString()!));
                        }
                    }
                }
            }
        }
    }
    return found.ToList();
}

static Notice PackageNotice(PackageId package, string packagesRoot, Manifest manifest, LicenceTexts texts, string[] allowed, List<string> problems)
{
    string dir = Path.Combine(packagesRoot, package.Id.ToLowerInvariant(), package.Version.ToLowerInvariant());
    string nuspecPath = Path.Combine(dir, package.Id.ToLowerInvariant() + ".nuspec");
    if (!File.Exists(nuspecPath))
    {
        throw new NoticesInputException($"{package}: {nuspecPath} not found. Restore the solution first.");
    }

    XElement metadata = XDocument.Load(nuspecPath).Root!.Elements().First(e => e.Name.LocalName == "metadata");
    string? Meta(string name) => metadata.Elements().FirstOrDefault(e => e.Name.LocalName == name)?.Value.Trim();
    XElement? licence = metadata.Elements().FirstOrDefault(e => e.Name.LocalName == "license");
    string copyright = Meta("copyright") ?? string.Empty;
    string source = Meta("projectUrl") ?? $"https://www.nuget.org/packages/{package.Id}/{package.Version}";

    string licenceId;
    string text;
    if (licence is not null && (string?)licence.Attribute("type") == "expression")
    {
        licenceId = licence.Value.Trim();
        text = texts.ForExpression(licenceId, copyright, package.ToString(), allowed, problems);
    }
    else if (licence is not null && (string?)licence.Attribute("type") == "file")
    {
        // A licence file can say anything, so it ships verbatim and must have been read and classified by a person.
        // The path comes from the package, so it must stay inside the package folder.
        string packageDir = Path.GetFullPath(dir);
        string licencePath = Path.GetFullPath(Path.Combine(packageDir, licence.Value.Trim()));
        if (!licencePath.StartsWith(packageDir + Path.DirectorySeparatorChar, StringComparison.Ordinal))
        {
            throw new NoticesInputException($"{package} names a licence file outside its package folder: {licence.Value.Trim()}");
        }

        text = Normalise(File.ReadAllText(licencePath));
        if (!manifest.ReviewedPackageLicences.TryGetValue(package.ToString(), out string? reviewed))
        {
            problems.Add($"{package} ships its own licence file. Read it, then record its SPDX identifier under reviewedPackageLicences in build/third-party/manifest.json.");
            reviewed = "unreviewed";
        }
        else if (!allowed.Contains(reviewed))
        {
            problems.Add($"{package} is licensed {reviewed}, which needs the owner's approval before it can ship.");
        }
        licenceId = reviewed;
    }
    else
    {
        problems.Add($"{package} declares no licence.");
        licenceId = "none";
        text = string.Empty;
    }

    // Apache-2.0 section 4(d) and similar: notices shipped inside a package travel with it.
    var extra = Directory.EnumerateFiles(dir)
        .Where(f => Regex.IsMatch(Path.GetFileName(f), @"^(THIRD[-_ ]?PARTY[-_ ]?NOTICES?|NOTICES?|AUTHORS)(\.(txt|md))?$", RegexOptions.IgnoreCase))
        .Order(StringComparer.Ordinal)
        .Select(f => (Path.GetFileName(f), Normalise(File.ReadAllText(f))))
        .ToList();

    return new Notice($"{package.Id} {package.Version}", source, licenceId, "NuGet package", null, text, extra);
}

static string Render(IReadOnlyList<Notice> notices)
{
    const string Rule = "--------------------------------------------------------------------------------";
    var sb = new StringBuilder();
    sb.Append("THIRD-PARTY NOTICES\n");
    sb.Append("===================\n\n");
    sb.Append("Minmini is licensed under the Apache License, Version 2.0 (see LICENSE).\n");
    sb.Append("This file lists the third-party material it contains or is derived from, with\n");
    sb.Append("the notices each licence requires. It is generated by build/notices.cs; do not\n");
    sb.Append("edit it by hand.\n\n");

    if (notices.Count == 0)
    {
        sb.Append("This build contains no third-party material.\n");
        return sb.ToString();
    }

    sb.Append(CultureInfo.InvariantCulture, $"Components: {notices.Count}\n");
    for (int i = 0; i < notices.Count; i++)
    {
        Notice n = notices[i];
        sb.Append('\n').Append(Rule).Append('\n');
        sb.Append(CultureInfo.InvariantCulture, $"{i + 1}. {n.Name}\n");
        sb.Append(CultureInfo.InvariantCulture, $"   Source:  {n.Source}\n");
        sb.Append(CultureInfo.InvariantCulture, $"   Licence: {n.Licence}\n");
        sb.Append(CultureInfo.InvariantCulture, $"   Used as: {n.UsedAs}\n");
        if (!string.IsNullOrEmpty(n.Changes))
        {
            sb.Append(CultureInfo.InvariantCulture, $"   Changes: {n.Changes}\n");
        }
        sb.Append(Rule).Append("\n\n");
        sb.Append(n.Text.TrimEnd()).Append('\n');
        foreach ((string file, string content) in n.ExtraNotices)
        {
            sb.Append(CultureInfo.InvariantCulture, $"\n--- {file} (shipped with {n.Name}) ---\n\n");
            sb.Append(content.TrimEnd()).Append('\n');
        }
    }
    return sb.ToString();
}

static string Normalise(string text) => text.Replace("\r\n", "\n", StringComparison.Ordinal);

internal sealed record PackageId(string Id, string Version) : IComparable<PackageId>
{
    public int CompareTo(PackageId? other) =>
        other is null ? 1 : string.CompareOrdinal(ToString().ToLowerInvariant(), other.ToString().ToLowerInvariant());

    public override string ToString() => $"{Id} {Version}";
}

internal sealed record Notice(
    string Name,
    string Source,
    string Licence,
    string UsedAs,
    string? Changes,
    string Text,
    IReadOnlyList<(string File, string Content)> ExtraNotices);

internal sealed class NoticesInputException(string message) : Exception(message);

internal sealed class LicenceTexts(string directory)
{
    private static readonly Regex s_placeholder = new(@"^[ \t]*Copyright[^\n]*(<year>|<owner>|<copyright holders>)[^\n]*$", RegexOptions.Multiline);
    private static readonly Regex s_blankRuns = new(@"\n{3,}");

    // Resolves a licence expression to the texts it requires: every licence joined by AND, and the
    // first allowed licence of those joined by OR. Parentheses and WITH exceptions are not supported
    // and are reported, so nothing is silently misread.
    public string ForExpression(string expression, string copyright, string component, string[] allowed, List<string> problems)
    {
        if (expression.Contains('(') || expression.Contains(" WITH ", StringComparison.OrdinalIgnoreCase))
        {
            problems.Add($"{component}: licence expression '{expression}' is too complex for this generator; review it by hand.");
            return string.Empty;
        }

        var chosen = new List<string>();
        foreach (string term in Regex.Split(expression, @"\s+AND\s+", RegexOptions.IgnoreCase))
        {
            string[] options = Regex.Split(term, @"\s+OR\s+", RegexOptions.IgnoreCase);
            string? pick = options.FirstOrDefault(o => allowed.Contains(o.Trim()));
            if (pick is null)
            {
                problems.Add($"{component}: licence '{term}' needs the owner's approval before it can ship.");
                continue;
            }
            chosen.Add(pick.Trim());
        }

        return string.Join("\n\n", chosen.Select(id => Text(id, copyright, component, problems)));
    }

    public string Text(string id, string copyright, string component, List<string> problems)
    {
        string path = Path.Combine(directory, id + ".txt");
        if (!File.Exists(path))
        {
            problems.Add($"{component}: no standard text for {id}. Add build/third-party/licences/{id}.txt from the SPDX licence list and record its source.");
            return string.Empty;
        }

        // The component's copyright line takes the place of the template's placeholder line, or leads the
        // text when the template has none. A missing copyright line is left blank rather than guessed.
        string template = File.ReadAllText(path).Replace("\r\n", "\n", StringComparison.Ordinal);
        string line = copyright.Trim();
        string text = s_placeholder.IsMatch(template)
            ? s_placeholder.Replace(template, line.Replace("$", "$$", StringComparison.Ordinal), 1)
            : line.Length == 0 ? template : $"{line}\n\n{template}";
        return s_blankRuns.Replace(text, "\n\n").Trim('\n');
    }
}

internal sealed record ManifestComponent(
    string Name,
    string Source,
    string Licence,
    string Copyright,
    string UsedAs,
    string? Changes,
    string? LicenceFile,
    IReadOnlyList<string>? ExtraNoticeFiles)
{
    public Notice ToNotice(string root, LicenceTexts texts, string[] allowed, List<string> problems)
    {
        if (!allowed.Contains(Licence))
        {
            problems.Add($"{Name}: licence '{Licence}' needs the owner's approval before it can ship.");
        }

        // A verbatim licence file from the component wins over the standard text.
        string text = LicenceFile is null
            ? texts.Text(Licence, Copyright, Name, problems)
            : ReadInput(root, LicenceFile);

        var extra = (ExtraNoticeFiles ?? [])
            .Select(f => (Path.GetFileName(f), ReadInput(root, f)))
            .ToList();

        return new Notice(Name, Source, Licence, UsedAs, Changes, text, extra);
    }

    private static string ReadInput(string root, string relativePath)
    {
        string path = Path.GetFullPath(Path.Combine(root, "build", "third-party", relativePath));
        string allowedRoot = Path.GetFullPath(Path.Combine(root, "build", "third-party")) + Path.DirectorySeparatorChar;
        if (!path.StartsWith(allowedRoot, StringComparison.Ordinal) || !File.Exists(path))
        {
            throw new NoticesInputException($"Notice input '{relativePath}' must be an existing file under build/third-party/.");
        }
        return File.ReadAllText(path).Replace("\r\n", "\n", StringComparison.Ordinal);
    }
}

internal sealed record Manifest(IReadOnlyList<ManifestComponent> Components, IReadOnlyDictionary<string, string> ReviewedPackageLicences)
{
    private static readonly JsonSerializerOptions s_options = new() { PropertyNameCaseInsensitive = true };

    public static Manifest Load(string path)
    {
        if (!File.Exists(path))
        {
            throw new NoticesInputException($"{path} not found.");
        }
        try
        {
            ManifestFile file = JsonSerializer.Deserialize<ManifestFile>(File.ReadAllText(path), s_options)
                ?? throw new NoticesInputException($"{path} is empty.");
            foreach (ManifestComponent c in file.Components ?? [])
            {
                if (string.IsNullOrWhiteSpace(c.Name) || string.IsNullOrWhiteSpace(c.Source) || string.IsNullOrWhiteSpace(c.Licence) || string.IsNullOrWhiteSpace(c.UsedAs))
                {
                    throw new NoticesInputException($"{path}: every component needs name, source, licence and usedAs.");
                }
            }
            return new Manifest(file.Components ?? [], file.ReviewedPackageLicences ?? new Dictionary<string, string>());
        }
        catch (JsonException ex)
        {
            throw new NoticesInputException($"{path} is not valid JSON: {ex.Message}");
        }
    }

    private sealed record ManifestFile(List<ManifestComponent>? Components, Dictionary<string, string>? ReviewedPackageLicences);
}

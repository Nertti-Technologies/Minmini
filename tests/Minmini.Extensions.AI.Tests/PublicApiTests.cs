using System.Reflection;
using Xunit;

namespace Minmini.Extensions.AI.Tests;

/// <summary>
/// Decisions 39-41: the public types of the two library packages, pinned. Everything else in the five assemblies is
/// internal, so a type cannot become public API, and a compatibility promise, without changing this list and the
/// documentation with it. This project references all five assemblies, so the check lives here.
/// </summary>
public sealed class PublicApiTests
{
    private static readonly string[] s_assemblies = ["Minmini.Gguf", "Minmini.Tokenizer", "Minmini.Kernels", "Minmini.Core", "Minmini.Extensions.AI"];

    private static readonly string[] s_public =
    [
        // Minmini package: loading and generating.
        "Minmini.ChatTurn",
        "Minmini.ChatTurnRole",
        "Minmini.GeneratedToken",
        "Minmini.GenerationOptions",
        "Minmini.ModelDownloadProgress",
        "Minmini.ModelInfo",
        "Minmini.ModelOptions",
        "Minmini.ModelSource",
        "Minmini.SamplingOptions",
        "Minmini.TernaryModel",

        // Minmini package: errors.
        "Minmini.DownloadErrorCodes",
        "Minmini.DownloadException",
        "Minmini.GenerationErrorCodes",
        "Minmini.GenerationException",
        "Minmini.MinminiException",
        "Minmini.ModelFileErrorCodes",
        "Minmini.ModelFileException",
        "Minmini.TokenizerErrorCodes",
        "Minmini.TokenizerException",

        // Minmini package: the model's tokenizer, through TernaryModel.Tokenizer.
        "Minmini.Tokenizer.ModelTokenizer",
        "Minmini.Tokenizer.TokenStreamDecoder",

        // Minmini.Extensions.AI package.
        "Minmini.MinminiExtensions",
    ];

    [Fact]
    public void The_public_types_are_exactly_the_documented_ones()
    {
        string[] exported =
        [
            .. from name in s_assemblies
               from type in Assembly.Load(name).GetExportedTypes()
               select type.FullName,
        ];
        Assert.Equal(s_public.Order(StringComparer.Ordinal), exported.Order(StringComparer.Ordinal));
    }

    [Fact]
    public void The_kernels_assembly_has_no_public_types() =>
        Assert.Empty(Assembly.Load("Minmini.Kernels").GetExportedTypes());

    /// <summary>
    /// P4-R1 m6: every public and protected member, with its signature, equals the checked-in PublicApi.txt, so any
    /// change to the API shows in review as a change to that file. After an intended change, run the tests once with
    /// MINMINI_UPDATE_PUBLIC_API set to the repository's tests/Minmini.Extensions.AI.Tests folder to rewrite it.
    /// </summary>
    [Fact]
    public void The_public_members_are_exactly_the_checked_in_list()
    {
        string actual = string.Join('\n', Members()) + "\n";
        string? update = Environment.GetEnvironmentVariable("MINMINI_UPDATE_PUBLIC_API");
        if (update is not null)
        {
            File.WriteAllText(Path.Combine(update, "PublicApi.txt"), actual);
        }

        string expected = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "PublicApi.txt")).ReplaceLineEndings("\n");
        Assert.Equal(expected, actual);
    }

    private const BindingFlags Visible = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

    private static IEnumerable<string> Members() =>
        from name in s_assemblies
        from type in Assembly.Load(name).GetExportedTypes()
        from line in new[] { Describe(type) }.Concat(
            from member in type.GetMembers(Visible)
            where IsVisible(member) && !IsAccessorOrCompilerGenerated(member)
            select $"{type.FullName}::{Describe(member)}")
        orderby line
        select line;

    private static string Describe(Type type) =>
        $"{type.FullName} : {(type.IsInterface ? "interface" : type.IsEnum ? "enum" : type.IsValueType ? "struct" : type.IsAbstract && type.IsSealed ? "static class" : type.IsAbstract ? "abstract class" : type.IsSealed ? "sealed class" : "class")}{(type.BaseType is { } b && b != typeof(object) && b != typeof(ValueType) && b != typeof(Enum) ? " " + Name(b) : "")}";

    private static string Describe(MemberInfo member) => member switch
    {
        ConstructorInfo c => $"{Access(c)} .ctor({Parameters(c)})",
        MethodInfo m => $"{Access(m)}{Modifiers(m)} {Name(m.ReturnType)} {m.Name}({Parameters(m)})",
        PropertyInfo p => $"{Access((p.GetMethod ?? p.SetMethod)!)}{Modifiers((p.GetMethod ?? p.SetMethod)!)} {Name(p.PropertyType)} {p.Name} {{{(p.GetMethod is { } g && IsVisible(g) ? " get;" : "")}{(p.SetMethod is { } s && IsVisible(s) ? (s.ReturnParameter.GetRequiredCustomModifiers().Any(t => t.Name == "IsExternalInit") ? " init;" : " set;") : "")} }}",
        FieldInfo f => $"{Access(f)}{(f.IsLiteral ? " const" : f.IsStatic ? " static" : "")}{(f.IsInitOnly ? " readonly" : "")} {Name(f.FieldType)} {f.Name}{(f.IsLiteral ? " = " + f.GetRawConstantValue() : "")}",
        EventInfo e => $"event {Name(e.EventHandlerType!)} {e.Name}",
        Type t => $"nested {t.Name}",
        _ => member.ToString()!,
    };

    private static bool IsVisible(MemberInfo member) => member switch
    {
        MethodBase m => m.IsPublic || m.IsFamily || m.IsFamilyOrAssembly,
        FieldInfo f => f.IsPublic || f.IsFamily || f.IsFamilyOrAssembly,
        PropertyInfo p => new[] { p.GetMethod, p.SetMethod }.Any(a => a is not null && IsVisible(a)),
        EventInfo e => e.AddMethod is { } a && IsVisible(a),
        Type t => t.IsNestedPublic || t.IsNestedFamily || t.IsNestedFamORAssem,
        _ => false,
    };

    private static bool IsAccessorOrCompilerGenerated(MemberInfo member) =>
        member is MethodInfo { IsSpecialName: true } || member.Name.Contains('<', StringComparison.Ordinal);

    private static string Modifiers(MethodInfo m) =>
        $"{(m.IsStatic ? " static" : "")}{(m.IsAbstract ? " abstract" : m.IsVirtual && !m.IsFinal ? " virtual" : "")}";

    private static string Access(MethodBase m) => m.IsPublic ? "public" : "protected";

    private static string Access(FieldInfo f) => f.IsPublic ? "public" : "protected";

    private static string Parameters(MethodBase m) =>
        string.Join(", ", m.GetParameters().Select(p => $"{Name(p.ParameterType)} {p.Name}{(p.HasDefaultValue ? " = " + (p.DefaultValue ?? "null") : "")}"));

    private static string Name(Type type) =>
        type.IsGenericType
            ? $"{type.Namespace}.{type.Name[..type.Name.IndexOf('`', StringComparison.Ordinal)]}<{string.Join(", ", type.GetGenericArguments().Select(Name))}>"
            : type.IsByRef ? "ref " + Name(type.GetElementType()!) : type.FullName ?? type.Name;
}

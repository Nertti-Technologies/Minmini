using System.Reflection;
using System.Text.RegularExpressions;
using System.Xml.Linq;
using Minmini.Gguf;
using Minmini.Tokenizer;
using Xunit;

namespace Minmini.Core.Tests;

/// <summary>
/// P2-T07: the MN codes are a public contract (ADR-006: every error a user can cause has a stable code). This pins
/// the whole catalogue, so renumbering, reusing or removing a code fails here; adding one means adding it below.
/// Ranges: MN1xxx model file, MN2xxx tokenizer, MN4xxx generation, MN5xxx downloads. MN3xxx (kernels) is free for
/// Phase 3.
/// </summary>
public sealed partial class ErrorCatalogueTests
{
    private static readonly (Type Codes, char Range)[] s_areas =
    [
        (typeof(ModelFileErrorCodes), '1'),
        (typeof(TokenizerErrorCodes), '2'),
        (typeof(GenerationErrorCodes), '4'),
        (typeof(DownloadErrorCodes), '5'),
    ];

    private static readonly Dictionary<string, string> s_catalogue = new()
    {
        ["MN1001"] = "ModelFileErrorCodes.NotGguf",
        ["MN1002"] = "ModelFileErrorCodes.UnsupportedVersion",
        ["MN1003"] = "ModelFileErrorCodes.LimitExceeded",
        ["MN1004"] = "ModelFileErrorCodes.UnexpectedTensorType",
        ["MN1005"] = "ModelFileErrorCodes.TensorShape",
        ["MN1006"] = "ModelFileErrorCodes.TensorLayout",
        ["MN1007"] = "ModelFileErrorCodes.Metadata",
        ["MN1008"] = "ModelFileErrorCodes.UnsupportedArchitecture",
        ["MN1009"] = "ModelFileErrorCodes.Io",
        ["MN1010"] = "ModelFileErrorCodes.TensorData",
        ["MN1011"] = "ModelFileErrorCodes.NotInManifest",
        ["MN2001"] = "TokenizerErrorCodes.UnsupportedModel",
        ["MN2002"] = "TokenizerErrorCodes.PreTokenizer",
        ["MN2003"] = "TokenizerErrorCodes.Vocabulary",
        ["MN2004"] = "TokenizerErrorCodes.ChatFormat",
        ["MN4001"] = "GenerationErrorCodes.InvalidOptions",
        ["MN4002"] = "GenerationErrorCodes.ContextFull",
        ["MN4003"] = "GenerationErrorCodes.NonFiniteLogits",
        ["MN4004"] = "GenerationErrorCodes.UnsupportedContent",
        ["MN4005"] = "GenerationErrorCodes.NoTextToken",
        ["MN5001"] = "DownloadErrorCodes.UnknownModel",
        ["MN5002"] = "DownloadErrorCodes.RefusedLocation",
        ["MN5003"] = "DownloadErrorCodes.Transfer",
        ["MN5004"] = "DownloadErrorCodes.Checksum",
        ["MN5005"] = "DownloadErrorCodes.Cache",
    };

    private static IEnumerable<(Type Codes, char Range, FieldInfo Field, string Code)> Codes() =>
        from area in s_areas
        from field in area.Codes.GetFields(BindingFlags.Public | BindingFlags.Static)
        select (area.Codes, area.Range, field, (string)field.GetRawConstantValue()!);

    [Fact]
    public void The_catalogue_is_exactly_the_published_codes() =>
        Assert.Equal(
            s_catalogue.OrderBy(p => p.Key, StringComparer.Ordinal),
            Codes().Select(c => KeyValuePair.Create(c.Code, $"{c.Codes.Name}.{c.Field.Name}")).OrderBy(p => p.Key, StringComparer.Ordinal));

    [Fact]
    public void Every_code_is_a_constant_in_its_range_and_unique()
    {
        foreach ((Type _, char range, FieldInfo field, string code) in Codes())
        {
            Assert.True(field.IsLiteral, $"{field.Name} must be a const, so it is compiled into callers.");
            Assert.Matches(CodePattern(), code);
            Assert.Equal(range, code[2]);
        }

        Assert.Equal(Codes().Count(), Codes().Select(c => c.Code).Distinct().Count());
    }

    [Fact]
    public void Every_code_is_documented()
    {
        foreach (IGrouping<Assembly, (Type Codes, char Range, FieldInfo Field, string Code)> assembly in Codes().GroupBy(c => c.Codes.Assembly))
        {
            XDocument docs = XDocument.Load(Path.ChangeExtension(assembly.Key.Location, ".xml"));
            foreach ((Type codes, char _, FieldInfo field, string _) in assembly)
            {
                string member = $"F:{codes.FullName}.{field.Name}";
                string? summary = docs.Descendants("member").SingleOrDefault(m => (string?)m.Attribute("name") == member)?.Element("summary")?.Value.Trim();
                Assert.False(string.IsNullOrEmpty(summary), $"{member} has no documentation.");
            }
        }
    }

    public static TheoryData<Exception, string> Exceptions() => new()
    {
        { new ModelFileException(ModelFileErrorCodes.NotGguf, "m."), "MN1001" },
        { new TokenizerException(TokenizerErrorCodes.Vocabulary, "m."), "MN2003" },
        { new GenerationException(GenerationErrorCodes.ContextFull, "m."), "MN4002" },
    };

    [Theory]
    [MemberData(nameof(Exceptions))]
    public void Every_exception_carries_its_code_in_text(Exception ex, string code)
    {
        Assert.StartsWith($"error {code}: ", ex.ToString(), StringComparison.Ordinal);
        Assert.True(ex.GetType().IsSealed);

        // Decision 29: one catch reads the code of any of them.
        MinminiException minmini = Assert.IsAssignableFrom<MinminiException>(ex);
        Assert.Equal(code, minmini.Code);
    }

    [Fact]
    public void Every_public_exception_derives_from_the_common_base()
    {
        Type[] exceptions =
        [
            .. from assembly in new[] { typeof(IModelFile).Assembly, typeof(ModelTokenizer).Assembly, typeof(TernaryModel).Assembly }
               from type in assembly.GetExportedTypes()
               where typeof(Exception).IsAssignableFrom(type)
               select type,
        ];
        Assert.Equal(5, exceptions.Length);
        Assert.All(exceptions, t => Assert.True(typeof(MinminiException).IsAssignableFrom(t), t.Name));
    }

    // P4-T06a: one `using Minmini;` catches any error and names its code, whichever assembly raised it.
    [Fact]
    public void Every_exception_and_code_class_is_in_the_root_namespace()
    {
        Type[] types =
        [
            .. from assembly in new[] { typeof(IModelFile).Assembly, typeof(ModelTokenizer).Assembly, typeof(TernaryModel).Assembly }
               from type in assembly.GetExportedTypes()
               where typeof(Exception).IsAssignableFrom(type) || type.Name.EndsWith("ErrorCodes", StringComparison.Ordinal)
               select type,
        ];
        Assert.Equal(9, types.Length);
        Assert.All(types, t => Assert.Equal("Minmini", t.Namespace));
    }

    [GeneratedRegex("^MN[1-9][0-9]{3}$")]
    private static partial Regex CodePattern();
}

/// <summary>P1-R3a: records whose constructors check nothing are outputs only, never trusted inputs.</summary>
public sealed class PublicRecordContractTests
{
    [Fact]
    public void No_public_api_takes_hyperparameters_as_input()
    {
        Type hyperparameters = typeof(BitNetHyperparameters);
        Assembly[] assemblies = [typeof(IModelFile).Assembly, typeof(ModelTokenizer).Assembly, typeof(TernaryModel).Assembly];
        string[] takers =
        [
            .. from type in assemblies.SelectMany(a => a.GetExportedTypes())
               where type != hyperparameters
               from method in type.GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly).Cast<MethodBase>()
                   .Concat(type.GetConstructors())
               where method.GetParameters().Any(p => p.ParameterType == hyperparameters)
               select $"{type.Name}.{method.Name}",
        ];
        Assert.Empty(takers);
    }
}

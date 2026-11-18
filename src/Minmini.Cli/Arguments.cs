using System.Globalization;

namespace Minmini.Cli;

/// <summary>A command line the user got wrong: printed with a hint, exit code 64.</summary>
internal sealed class UsageException(string message) : Exception(message);

/// <summary>
/// Options after the command name, as <c>--name value</c>, <c>-n value</c> or a bare <c>--flag</c>. Every option is
/// declared by the command; an unknown, repeated or malformed one is a usage error, never ignored.
/// </summary>
internal sealed class Arguments
{
    private readonly Dictionary<string, string> _values = new(StringComparer.Ordinal);
    private readonly HashSet<string> _flags = new(StringComparer.Ordinal);

    private Arguments()
    {
    }

    /// <param name="args">The arguments after the command name.</param>
    /// <param name="options">Options that take a value, by long name, each with an optional one-letter alias.</param>
    /// <param name="flags">Options without a value, by long name, each with an optional one-letter alias.</param>
    public static Arguments Parse(IReadOnlyList<string> args, IReadOnlyDictionary<string, char?> options, IReadOnlyDictionary<string, char?> flags)
    {
        var parsed = new Arguments();
        for (int i = 0; i < args.Count; i++)
        {
            string name = LongName(args[i], options, flags);
            if (flags.ContainsKey(name))
            {
                if (!parsed._flags.Add(name))
                {
                    throw new UsageException($"--{name} is given twice.");
                }

                continue;
            }

            if (i + 1 >= args.Count)
            {
                throw new UsageException($"--{name} needs a value.");
            }

            if (!parsed._values.TryAdd(name, args[++i]))
            {
                throw new UsageException($"--{name} is given twice.");
            }
        }

        return parsed;
    }

    public bool Has(string flag) => _flags.Contains(flag);

    public string? Text(string name) => _values.GetValueOrDefault(name);

    public string Required(string name) => Text(name) ?? throw new UsageException($"--{name} is required.");

    public int? Integer(string name, int minimum, int maximum) =>
        Number<int>(name, s => int.TryParse(s, NumberStyles.None, CultureInfo.InvariantCulture, out int v) && v >= minimum && v <= maximum ? v : null, $"a whole number from {minimum} to {maximum}");

    public float? Decimal(string name, float minimum, float maximum) =>
        Number<float>(name, s => float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out float v) && float.IsFinite(v) && v >= minimum && v <= maximum ? v : null, $"a number from {minimum.ToString(CultureInfo.InvariantCulture)} to {maximum.ToString(CultureInfo.InvariantCulture)}");

    public ulong? Unsigned(string name) =>
        Number<ulong>(name, s => ulong.TryParse(s, NumberStyles.None, CultureInfo.InvariantCulture, out ulong v) ? v : null, "a whole number, 0 or more");

    private T? Number<T>(string name, Func<string, T?> parse, string expected)
        where T : struct
    {
        string? text = Text(name);
        return text is null ? null : parse(text) ?? throw new UsageException($"--{name} must be {expected}, but is '{text}'.");
    }

    private static string LongName(string arg, IReadOnlyDictionary<string, char?> options, IReadOnlyDictionary<string, char?> flags)
    {
        if (arg.StartsWith("--", StringComparison.Ordinal) && arg.Length > 2)
        {
            string name = arg[2..];
            return options.ContainsKey(name) || flags.ContainsKey(name) ? name : throw new UsageException($"Unknown option {arg}.");
        }

        if (arg.Length == 2 && arg[0] == '-')
        {
            foreach (KeyValuePair<string, char?> option in options.Concat(flags))
            {
                if (option.Value == arg[1])
                {
                    return option.Key;
                }
            }

            throw new UsageException($"Unknown option {arg}.");
        }

        // The argument itself is not repeated: it may be a word of a prompt that lost its -p (P4-R2 I9).
        throw new UsageException("Unexpected argument; options start with --, and text with spaces needs quotes.");
    }
}

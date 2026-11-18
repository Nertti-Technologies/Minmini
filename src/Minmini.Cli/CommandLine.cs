using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using Minmini.Gguf;
using Minmini.Tokenizer;

namespace Minmini.Cli;

/// <summary>
/// The <c>minmini</c> commands: run, verify and bench (ADR-006). Replies go to standard output; status, timings and
/// errors go to standard error, so a reply can be piped on its own. Prompts and replies are never written anywhere
/// else. Exit codes: 0 success, 1 a Minmini error (its MN code is printed), 64 a usage error, 130 cancelled.
/// </summary>
internal sealed class CommandLine(Func<ModelSource, ModelOptions, CancellationToken, Task<TernaryModel>> load, TextWriter output, TextWriter error)
{
    public const int Success = 0;
    public const int Failed = 1;
    public const int Usage = 64;
    public const int Cancelled = 130;

    private const string DefaultBenchPrompt = "Explain in two sentences what a ternary weight is.";

    private static readonly Dictionary<string, char?> s_modelOptions = new() { ["model"] = 'm', ["cache"] = null, ["context"] = null };
    private static readonly Dictionary<string, char?> s_noFlags = new();

    private static readonly Dictionary<string, char?> s_runOptions = new(s_modelOptions)
    {
        ["prompt"] = 'p', ["system"] = null, ["max-tokens"] = null, ["temperature"] = null, ["top-k"] = null, ["top-p"] = null, ["seed"] = null,
    };

    private static readonly Dictionary<string, char?> s_benchOptions = new(s_modelOptions)
    {
        ["prompt"] = 'p', ["max-tokens"] = null, ["runs"] = null, ["warmup"] = null,
    };

    public async Task<int> RunAsync(IReadOnlyList<string> args, CancellationToken cancellationToken)
    {
        try
        {
            if (args.Count == 0)
            {
                throw new UsageException("Name a command.");
            }

            string command = args[0];
            string[] rest = [.. args.Skip(1)];
            if (rest.Contains("--help") || rest.Contains("-h"))
            {
                await Text(output, Help(command), cancellationToken).ConfigureAwait(false);
                return Success;
            }

            switch (command)
            {
                case "--help" or "-h" or "help":
                    await Text(output, Help(null), cancellationToken).ConfigureAwait(false);
                    return Success;
                case "--version":
                    await Line(output, Version(), cancellationToken).ConfigureAwait(false);
                    return Success;
                case "run":
                    return await RunCommandAsync(Arguments.Parse(rest, s_runOptions, new Dictionary<string, char?> { ["quiet"] = 'q' }), cancellationToken).ConfigureAwait(false);
                case "verify":
                    return await VerifyAsync(Arguments.Parse(rest, s_modelOptions, s_noFlags), cancellationToken).ConfigureAwait(false);
                case "bench":
                    return await BenchAsync(Arguments.Parse(rest, s_benchOptions, s_noFlags), args, cancellationToken).ConfigureAwait(false);
                default:
                    throw new UsageException($"Unknown command '{command}'.");
            }
        }
        catch (UsageException ex)
        {
            await Line(error, $"minmini: {ex.Message} Run 'minmini --help' for usage.", CancellationToken.None).ConfigureAwait(false);
            return Usage;
        }
        catch (MinminiException ex)
        {
            await Line(error, $"error {ex.Code}: {ex.Message}", CancellationToken.None).ConfigureAwait(false);
            return Failed;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            await Line(error, "minmini: cancelled.", CancellationToken.None).ConfigureAwait(false);
            return Cancelled;
        }
    }

    /// <summary>
    /// A model argument: an existing file, else a hub repository written <c>owner/name</c>, else a file path (which
    /// then fails as a missing file, MN1009).
    /// </summary>
    internal static ModelSource Source(string model) =>
        !File.Exists(model) && !Path.IsPathRooted(model) && !model.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
            && model.Count(c => c == '/') == 1 && !model.StartsWith('.') && !model.Contains('\\', StringComparison.Ordinal)
            ? ModelSource.FromHub(model)
            : ModelSource.FromFile(model);

    private async Task<TernaryModel> LoadAsync(Arguments arguments, CancellationToken cancellationToken)
    {
        string model = arguments.Required("model");
        long reported = -1;
        var options = new ModelOptions
        {
            ContextTokens = arguments.Integer("context", 2, int.MaxValue),
            CacheDirectory = arguments.Text("cache"),

            // About every tenth of the file, so a slow download still shows it is moving.
            DownloadProgress = new InlineProgress<ModelDownloadProgress>(p =>
            {
                long tenth = p.BytesReceived * 10 / p.TotalBytes;
                if (tenth != reported)
                {
                    reported = tenth;
                    error.WriteLine($"download  {p.BytesReceived / 1_000_000:N0} / {p.TotalBytes / 1_000_000:N0} MB");
                }
            }),
        };

        return await load(Source(model), options, cancellationToken).ConfigureAwait(false);
    }

    private async Task<int> RunCommandAsync(Arguments arguments, CancellationToken cancellationToken)
    {
        string prompt = arguments.Required("prompt");
        var defaults = new SamplingOptions();
        var generation = new GenerationOptions
        {
            MaxTokens = arguments.Integer("max-tokens", 1, int.MaxValue) ?? new GenerationOptions().MaxTokens,
            Sampling = defaults with
            {
                Temperature = arguments.Decimal("temperature", 0f, 100f) ?? defaults.Temperature,
                TopK = arguments.Integer("top-k", 0, int.MaxValue) ?? defaults.TopK,
                TopP = arguments.Decimal("top-p", float.Epsilon, 1f) ?? defaults.TopP,
                Seed = arguments.Unsigned("seed"),
            },
        };

        List<ChatTurn> turns = [];
        if (arguments.Text("system") is string system)
        {
            turns.Add(new ChatTurn(ChatTurnRole.System, system));
        }

        turns.Add(new ChatTurn(ChatTurnRole.User, prompt));
        bool quiet = arguments.Has("quiet");

        TernaryModel model = await LoadAsync(arguments, cancellationToken).ConfigureAwait(false);
        await using System.Runtime.CompilerServices.ConfiguredAsyncDisposable disposeModel = model.ConfigureAwait(false);
        if (!quiet)
        {
            await Header(model, cancellationToken).ConfigureAwait(false);
        }

        Reply reply = await GenerateAsync(model, turns, generation, write: true, cancellationToken).ConfigureAwait(false);
        await Line(output, "", cancellationToken).ConfigureAwait(false);
        if (!quiet)
        {
            string after = reply.Tokens > 1
                ? string.Create(CultureInfo.InvariantCulture, $", then {reply.GenerationSpeed:0.0} tok/s")
                : "";
            await Line(error, string.Create(
                CultureInfo.InvariantCulture,
                $"\noutput    {reply.Tokens} {(reply.Tokens == 1 ? "token" : "tokens")}    {reply.Total.TotalSeconds:0.00} s   (first token after {reply.FirstToken.TotalSeconds:0.00} s{after})"), cancellationToken).ConfigureAwait(false);
        }

        return Success;
    }

    private async Task<int> VerifyAsync(Arguments arguments, CancellationToken cancellationToken)
    {
        TernaryModel model = await LoadAsync(arguments, cancellationToken).ConfigureAwait(false);
        await using System.Runtime.CompilerServices.ConfiguredAsyncDisposable disposeModel = model.ConfigureAwait(false);
        await Header(model, cancellationToken).ConfigureAwait(false);
        return Success;
    }

    private async Task<int> BenchAsync(Arguments arguments, IReadOnlyList<string> args, CancellationToken cancellationToken)
    {
        string prompt = arguments.Text("prompt") ?? DefaultBenchPrompt;
        int maxTokens = arguments.Integer("max-tokens", 2, int.MaxValue) ?? 64;
        int runs = arguments.Integer("runs", 1, 10_000) ?? 10;
        int warmup = arguments.Integer("warmup", 0, 10_000) ?? 1;

        // Greedy, so every run does identical work (ADR-003 fairness rules).
        var generation = new GenerationOptions { Sampling = SamplingOptions.Greedy, MaxTokens = maxTokens };
        ChatTurn[] turns = [new(ChatTurnRole.User, prompt)];

        long start = Stopwatch.GetTimestamp();
        TernaryModel model = await LoadAsync(arguments, cancellationToken).ConfigureAwait(false);
        await using System.Runtime.CompilerServices.ConfiguredAsyncDisposable disposeModel = model.ConfigureAwait(false);
        TimeSpan load = Stopwatch.GetElapsedTime(start);

        var measured = new List<(Reply Reply, long PeakBytes)>();
        for (int i = 0; i < warmup + runs; i++)
        {
            using var sampler = new PeakMemorySampler();
            Reply reply = await GenerateAsync(model, turns, generation, write: false, cancellationToken).ConfigureAwait(false);
            long peak = await sampler.StopAsync().ConfigureAwait(false);
            if (reply.Tokens < 2)
            {
                throw new UsageException("The reply was shorter than 2 tokens, too short to time generation. Use another --prompt.");
            }

            if (i >= warmup)
            {
                measured.Add((reply, peak));
                if (reply.Tokens != measured[0].Reply.Tokens)
                {
                    await Line(error, "minmini: greedy runs produced different token counts, so they are not comparable. Nothing was reported.", cancellationToken).ConfigureAwait(false);
                    return Failed;
                }
            }
        }

        await Line(output, BenchReport(model, args, prompt == DefaultBenchPrompt, load, warmup, measured), cancellationToken).ConfigureAwait(false);
        return Success;
    }

    private static string BenchReport(TernaryModel model, IReadOnlyList<string> args, bool defaultPrompt, TimeSpan load, int warmup, List<(Reply Reply, long PeakBytes)> runs)
    {
        // The prompt is user text: the report, which is meant to be published, shows its length, not the text.
        var command = new List<string>();
        for (int i = 0; i < args.Count; i++)
        {
            bool isPrompt = i > 0 && (args[i - 1] is "--prompt" or "-p");
            command.Add(isPrompt ? $"<prompt, {args[i].Length} characters>" : args[i]);
        }

        var report = new System.Text.StringBuilder();
        void Line(FormattableString text) => report.AppendLine(text.ToString(CultureInfo.InvariantCulture));
        Line($"minmini bench {Version()}");
        Line($"model        {model.Info.Name}, kernel {model.Info.Kernel}");
        Line($"machine      {RuntimeInformation.ProcessArchitecture}, {RuntimeInformation.OSDescription}, {Environment.ProcessorCount} logical processors, {RuntimeInformation.FrameworkDescription}");
        Line($"command      minmini {string.Join(' ', command)}{(defaultPrompt ? "  (default prompt)" : "")}");
        Line($"load         {load.TotalSeconds:0.00} s (one load)");
        Line($"runs         {runs.Count} measured, {warmup} warm-up discarded; greedy; {runs[0].Reply.Tokens} tokens each");
        Line($"{"",-27}{"median",10}{"min",10}{"max",10}{"spread",9}");
        Stat(report, "first token (s)", runs.Select(r => r.Reply.FirstToken.TotalSeconds), "0.000");
        Stat(report, "generation (tok/s)", runs.Select(r => r.Reply.GenerationSpeed), "0.00");
        Stat(report, "peak memory (MB)", runs.Select(r => r.PeakBytes / 1_000_000.0), "0");
        Line($"not measured prompt speed (needs the prompt token count) and kernel speed (Phase 3 micro-benchmarks)");
        Line($"peak memory is the process working set, sampled every {PeakMemorySampler.Interval.TotalMilliseconds:0} ms; record the CPU model by hand");
        if (runs.Count < 10)
        {
            Line($"note         fewer than 10 measured runs: not a publishable result under ADR-003");
        }

        return report.ToString().TrimEnd();
    }

    private static void Stat(System.Text.StringBuilder report, string label, IEnumerable<double> values, string format)
    {
        double[] sorted = [.. values.Order()];
        double median = sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[(sorted.Length / 2) - 1] + sorted[sorted.Length / 2]) / 2;
        double spread = median > 0 ? (sorted[^1] - sorted[0]) / median : 0;
        report.AppendLine(string.Create(
            CultureInfo.InvariantCulture,
            $"{label,-27}{median.ToString(format, CultureInfo.InvariantCulture),10}{sorted[0].ToString(format, CultureInfo.InvariantCulture),10}{sorted[^1].ToString(format, CultureInfo.InvariantCulture),10}{spread.ToString("0%", CultureInfo.InvariantCulture),9}"));
    }

    private async Task<Reply> GenerateAsync(TernaryModel model, IReadOnlyList<ChatTurn> turns, GenerationOptions options, bool write, CancellationToken cancellationToken)
    {
        long start = Stopwatch.GetTimestamp();
        long first = 0;
        long last = 0;
        int items = 0;
        int lastId = -1;
        bool lastIsFlush = false;
        await foreach (GeneratedToken token in model.GenerateAsync(turns, options, cancellationToken).ConfigureAwait(false))
        {
            last = Stopwatch.GetTimestamp();
            first = first == 0 ? last : first;

            // The model's documented end-of-reply item repeats the previous ID with U+FFFD; it is not a new token.
            lastIsFlush = token.Id == lastId && token.Text == "�";
            lastId = token.Id;
            items++;
            if (write)
            {
                await Text(output, token.Text, cancellationToken).ConfigureAwait(false);
                await output.FlushAsync(cancellationToken).ConfigureAwait(false);
            }
        }

        long end = Stopwatch.GetTimestamp();
        int tokens = lastIsFlush ? items - 1 : items;
        TimeSpan firstToken = first == 0 ? TimeSpan.Zero : Stopwatch.GetElapsedTime(start, first);
        TimeSpan generating = first == 0 ? TimeSpan.Zero : Stopwatch.GetElapsedTime(first, last);

        // ADR-003 generation speed excludes the prompt: tokens after the first, over the time after the first.
        double speed = tokens > 1 && generating > TimeSpan.Zero ? (tokens - 1) / generating.TotalSeconds : 0;
        return new Reply(tokens, Stopwatch.GetElapsedTime(start, end), firstToken, speed);
    }

    private async Task Header(TernaryModel model, CancellationToken cancellationToken)
    {
        await Line(error, $"model     {model.Info.Name}   format I2_S   context {model.Info.ContextTokens} tokens", cancellationToken).ConfigureAwait(false);
        await Line(error, "verify    sha256 ok   metadata ok", cancellationToken).ConfigureAwait(false);
        await Line(error, $"kernel    {model.Info.Kernel}", cancellationToken).ConfigureAwait(false);
    }

    private static Task Text(TextWriter writer, string text, CancellationToken cancellationToken) => writer.WriteAsync(text.AsMemory(), cancellationToken);

    private static Task Line(TextWriter writer, string text, CancellationToken cancellationToken) => writer.WriteLineAsync(text.AsMemory(), cancellationToken);

    private static string Version() =>
        typeof(CommandLine).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "unknown";

    private static string Help(string? command) => command switch
    {
        "run" => """
            Usage: minmini run -m <model> -p <prompt> [options]

            Generates a reply. The reply goes to standard output; status and timings to standard error.

              -m, --model <model>     a GGUF file, or the hub repository microsoft/bitnet-b1.58-2B-4T-gguf
              -p, --prompt <text>     the user message
                  --system <text>     a system message before it
                  --max-tokens <n>    most tokens to generate (default 512)
                  --temperature <t>   0 for greedy (default 0.8)
                  --top-k <n>         0 turns it off (default 40)
                  --top-p <p>         1 turns it off (default 0.95)
                  --seed <n>          repeatable sampling
                  --context <n>       context length in tokens (default: the model's)
                  --cache <folder>    where downloaded models are kept (default: the per-user cache)
              -q, --quiet             print only the reply

            """,
        "verify" => """
            Usage: minmini verify -m <model> [--cache <folder>]

            Checks a model completely: file structure and metadata, every tensor, and the SHA-256 against the models
            Minmini supports. Downloads a hub model first if it is not cached. Exit code 0 when it passes.

            """,
        "bench" => """
            Usage: minmini bench -m <model> [options]

            Times greedy generation as in ADR-003: warm-up runs are discarded, then median, min, max and spread of
            the measured runs. Publish only results from at least 10 runs on mains power with nothing else heavy running.

              -m, --model <model>     a GGUF file, or a hub repository
              -p, --prompt <text>     the prompt (default: a fixed benchmark prompt)
                  --max-tokens <n>    tokens per run (default 64)
                  --runs <n>          measured runs (default 10)
                  --warmup <n>        discarded runs first (default 1)
                  --context <n>, --cache <folder>   as for run

            """,
        _ => """
            Usage: minmini <command> [options]

            Commands:
              run      generate a reply to a prompt
              verify   check a model file completely
              bench    time generation

            Run 'minmini <command> --help' for its options, 'minmini --version' for the version.

            """,
    };

    private sealed record Reply(int Tokens, TimeSpan Total, TimeSpan FirstToken, double GenerationSpeed);

    // Progress<T> posts to the thread pool, so lines could print after the load returns; this reports inline.
    private sealed class InlineProgress<T>(Action<T> report) : IProgress<T>
    {
        public void Report(T value) => report(value);
    }
}

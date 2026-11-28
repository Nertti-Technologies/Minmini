using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime;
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

    private static readonly Dictionary<string, char?> s_modelOptions = new() { ["model"] = 'm', ["cache"] = null, ["context"] = null, ["threads"] = null };
    // Every command takes --help; it counts only where an option can stand, so `-p --help` is a prompt (P4-R3c).
    private static readonly Dictionary<string, char?> s_helpFlag = new() { ["help"] = 'h' };
    private static readonly Dictionary<string, char?> s_runFlags = new() { ["help"] = 'h', ["quiet"] = 'q' };
    private static readonly Dictionary<string, char?> s_benchFlags = new() { ["help"] = 'h', ["kernels"] = null, ["ignore-end"] = null };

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
            switch (command)
            {
                case "--help" or "-h" or "help":
                    // `help run` is the same as `run --help`.
                    await Text(output, Help(rest.FirstOrDefault()), cancellationToken).ConfigureAwait(false);
                    return Success;
                case "--version":
                    await Line(output, Version(), cancellationToken).ConfigureAwait(false);
                    return Success;
                case "run":
                {
                    Arguments arguments = Arguments.Parse(rest, s_runOptions, s_runFlags);
                    return arguments.Has("help") ? await HelpAsync(command, cancellationToken).ConfigureAwait(false) : await RunCommandAsync(arguments, cancellationToken).ConfigureAwait(false);
                }

                case "verify":
                {
                    Arguments arguments = Arguments.Parse(rest, s_modelOptions, s_helpFlag);
                    return arguments.Has("help") ? await HelpAsync(command, cancellationToken).ConfigureAwait(false) : await VerifyAsync(arguments, cancellationToken).ConfigureAwait(false);
                }

                case "bench":
                {
                    Arguments arguments = Arguments.Parse(rest, s_benchOptions, s_benchFlags);
                    return arguments.Has("help") ? await HelpAsync(command, cancellationToken).ConfigureAwait(false) : await BenchAsync(arguments, args, cancellationToken).ConfigureAwait(false);
                }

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
        catch (IOException ex)
        {
            // Usually standard output closed early, as in `minmini run ... | head`; the documented codes still hold.
            await TryLine(error, $"minmini: could not write the output ({ex.Message}).").ConfigureAwait(false);
            return Failed;
        }
#pragma warning disable CA1031 // Last resort, so the documented exit codes hold and no stack trace is printed (P4-R1 m4).
        catch (Exception ex)
#pragma warning restore CA1031
        {
            await TryLine(error, $"minmini: unexpected error ({ex.GetType().Name}). Please report it with the command you ran.").ConfigureAwait(false);
            return Failed;
        }
    }

    private async Task<int> HelpAsync(string command, CancellationToken cancellationToken)
    {
        await Text(output, Help(command), cancellationToken).ConfigureAwait(false);
        return Success;
    }

    // Reports on standard error, which may itself be closed; then there is nowhere left to report.
    private static async Task TryLine(TextWriter writer, string text)
    {
        try
        {
            await Line(writer, text, CancellationToken.None).ConfigureAwait(false);
        }
        catch (IOException)
        {
        }
    }

    /// <summary>
    /// A model argument: an existing file; else a hub repository if it is written <c>owner/name</c> (one slash, not
    /// rooted, not starting with a dot, not ending in <c>.gguf</c>), so a missing <c>data/model</c> is an unknown
    /// repository (MN5001); else a file path, which then fails as a missing file (MN1009).
    /// </summary>
    internal static ModelSource Source(string model) => IsHub(model) ? ModelSource.FromHub(model) : ModelSource.FromFile(model);

    private static bool IsHub(string model) =>
        !File.Exists(model) && !Path.IsPathRooted(model) && !model.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
            && model.Count(c => c == '/') == 1 && !model.StartsWith('.') && !model.Contains('\\', StringComparison.Ordinal);

    // `threads`, when given, replaces --threads: bench parses its own list of counts.
    private async Task<TernaryModel> LoadAsync(Arguments arguments, CancellationToken cancellationToken, int? threads = null)
    {
        string model = arguments.Required("model");
        if (string.IsNullOrWhiteSpace(model) || model.Contains('\0', StringComparison.Ordinal))
        {
            throw new UsageException("--model must name a model file or a hub repository.");
        }

        long reported = -1;
        var options = new ModelOptions
        {
            ContextTokens = arguments.Integer("context", 2, int.MaxValue),
            Threads = threads ?? arguments.Integer("threads", 1, Environment.ProcessorCount),
            CacheDirectory = arguments.Text("cache"),

            // About every tenth of the file, so a slow download still shows it is moving.
            DownloadProgress = new InlineProgress<ModelDownloadProgress>(p =>
            {
                long tenth = p.BytesReceived * 10 / p.TotalBytes;
                if (tenth != reported)
                {
                    reported = tenth;
                    error.WriteLine($"download  {(p.BytesReceived / 1_000_000).ToString("N0", CultureInfo.InvariantCulture)} / {(p.TotalBytes / 1_000_000).ToString("N0", CultureInfo.InvariantCulture)} MB");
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

        Reply reply = await GenerateAsync(model, turns, generation, write: true, ignoreEnd: false, cancellationToken).ConfigureAwait(false);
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
        if (arguments.Has("kernels"))
        {
            return await KernelBenchAsync(arguments, args, cancellationToken).ConfigureAwait(false);
        }

        string prompt = arguments.Text("prompt") ?? DefaultBenchPrompt;
        int maxTokens = arguments.Integer("max-tokens", 2, int.MaxValue) ?? 64;
        int runs = arguments.Integer("runs", 1, 10_000) ?? 10;
        int warmup = arguments.Integer("warmup", 0, 10_000) ?? 1;

        // ADR-003 asks for 1 thread, the performance cores and all cores; --threads 1,12,16 runs each in turn.
        List<int?> threadCounts = ThreadCounts(arguments.Text("threads"));

        // Greedy, so every run does identical work (ADR-003 fairness rules).
        var generation = new GenerationOptions { Sampling = SamplingOptions.Greedy, MaxTokens = maxTokens };
        ChatTurn[] turns = [new(ChatTurnRole.User, prompt)];

        int? replyTokens = null;
        foreach (int? threads in threadCounts)
        {
            int code = await BenchOnceAsync(arguments, args, threads, prompt, turns, generation, runs, warmup, replyTokens, cancellationToken).ConfigureAwait(false);
            if (code < 0)
            {
                return Failed;
            }

            replyTokens = code;

            // The model just disposed still holds its weights (the official file is 1,187,801,280 bytes) until a
            // collection frees them, and the next thread count's peak memory would count both: measured 28 Nov at 12
            // threads after 1 and 6, 2,668 MB on Linux x64 against 1,334 MB in a fresh process, and on Windows x64
            // 1,377 MB at 1 thread then 2,658 MB at 6. Freed here, outside every measured run; later thread counts
            // still read about 120 MB above a fresh process (1,454 MB on Linux x64), so published figures say so.
            GCSettings.LargeObjectHeapCompactionMode = GCLargeObjectHeapCompactionMode.CompactOnce;
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
        }

        return Success;
    }

    // ADR-003 kernel speed: each kernel this CPU runs, on the official model's four shapes, then each head kernel on
    // the output head, at each thread count
    // (default 1 and all logical processors). Runs on a dedicated thread: it is CPU-bound for many seconds.
    private async Task<int> KernelBenchAsync(Arguments arguments, IReadOnlyList<string> args, CancellationToken cancellationToken)
    {
        foreach (string option in new[] { "model", "prompt", "max-tokens", "context", "cache", "ignore-end" })
        {
            if (arguments.Text(option) is not null || (option == "ignore-end" && arguments.Has(option)))
            {
                throw new UsageException($"--kernels measures the kernels alone, without a model; --{option} does not apply. It takes --runs, --warmup and --threads.");
            }
        }

        int runs = arguments.Integer("runs", 1, 10_000) ?? 10;
        int warmup = arguments.Integer("warmup", 0, 10_000) ?? 1;
        int[] threadCounts = arguments.Text("threads") is null
            ? [.. new[] { 1, Environment.ProcessorCount }.Distinct()]
            : [.. ThreadCounts(arguments.Text("threads")).Select(t => t!.Value)];

        var timings = await Task.Factory.StartNew(
            () =>
            {
                var all = new List<KernelBenchmark.Timing>();
                foreach (string kernel in KernelBenchmark.Kernels())
                {
                    foreach (KernelBenchmark.Shape shape in KernelBenchmark.OfficialShapes)
                    {
                        foreach (int threads in threadCounts)
                        {
                            all.Add(KernelBenchmark.Measure(kernel, shape, threads, warmup, runs, KernelRunLength, cancellationToken));
                        }
                    }
                }

                // Built once for every head kernel and thread count: 656 MB for the official head.
                KernelBenchmark.HeadInputs head = KernelBenchmark.PrepareHead(KernelBenchmark.HeadShape);
                foreach (string kernel in KernelBenchmark.HeadKernels())
                {
                    foreach (int threads in threadCounts)
                    {
                        all.Add(KernelBenchmark.MeasureHead(kernel, head, threads, warmup, runs, KernelRunLength, cancellationToken));
                    }
                }

                return all;
            },
            cancellationToken,
            TaskCreationOptions.LongRunning,
            TaskScheduler.Default).ConfigureAwait(false);

        await Line(output, KernelBenchReport(args, warmup, runs, timings), cancellationToken).ConfigureAwait(false);
        if (timings.Any(t => !t.MatchesScalar))
        {
            await Line(error, "minmini: a kernel's output differed from the scalar kernel on one thread; its timings are not valid.", cancellationToken).ConfigureAwait(false);
            return Failed;
        }

        return Success;
    }

    /// <summary>Target length of a measured run: long against timer resolution and thread hand-offs. An estimate.</summary>
    private static readonly TimeSpan KernelRunLength = TimeSpan.FromMilliseconds(100);

    private static string KernelBenchReport(IReadOnlyList<string> args, int warmup, int runs, List<KernelBenchmark.Timing> timings)
    {
        var report = new System.Text.StringBuilder();
        void Line(FormattableString text) => report.AppendLine(text.ToString(CultureInfo.InvariantCulture));
        Line($"minmini bench --kernels {Version()}");
        Line($"machine      {RuntimeInformation.ProcessArchitecture}, {RuntimeInformation.OSDescription}, {Environment.ProcessorCount} logical processors, {RuntimeInformation.FrameworkDescription}");
        Line($"cpu features {KernelBenchmark.Features}");
        Line($"command      minmini {string.Join(' ', args)}");
        Line($"method       ns per matrix-vector product; synthetic ternary weights and int8 activations (fixed seed) in the official model's shapes, and the output head on synthetic halves and float activations; rows split across threads as in generation");
        Line($"runs         {runs} measured of about {KernelRunLength.TotalMilliseconds:0} ms each, {warmup} warm-up discarded; output checked equal to the scalar kernel on one thread (head: same float bits)");
        Line($"{"kernel",-10}{"shape",-11}{"rows x inputs",15}{"threads",8}{"median ns",13}{"min",13}{"max",13}{"spread",8}{"weights/ns",12}");
        foreach (KernelBenchmark.Timing t in timings)
        {
            double[] sorted = [.. t.Nanoseconds.Order()];
            double median = sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[(sorted.Length / 2) - 1] + sorted[sorted.Length / 2]) / 2;
            double spread = median > 0 ? (sorted[^1] - sorted[0]) / median : 0;
            double weightsPerNs = (double)t.Shape.Rows * t.Shape.Inputs / median;
            Line($"{t.Kernel,-10}{t.Shape.Name,-11}{$"{t.Shape.Rows} x {t.Shape.Inputs}",15}{t.Threads,8}{median,13:0}{sorted[0],13:0}{sorted[^1],13:0}{spread,8:0%}{weightsPerNs,12:0.00}{(t.MatchesScalar ? "" : "  OUTPUT DIFFERS")}");
        }

        if (runs < 10)
        {
            Line($"note         fewer than 10 measured runs: not a publishable result under ADR-003");
        }

        return report.ToString();
    }

    // A comma-separated list of distinct thread counts, or one null for the default.
    private static List<int?> ThreadCounts(string? text)
    {
        if (text is null)
        {
            return [null];
        }

        var counts = new List<int?>();
        foreach (string part in text.Split(','))
        {
            if (!int.TryParse(part, NumberStyles.None, CultureInfo.InvariantCulture, out int count) || count < 1 || count > Environment.ProcessorCount || counts.Contains(count))
            {
                throw new UsageException($"--threads must be distinct whole numbers from 1 to {Environment.ProcessorCount}, separated by commas.");
            }

            counts.Add(count);
        }

        return counts;
    }

    // One load and its runs at one thread count; prints its report. Returns the reply's token count, or -1 if the
    // runs were not comparable, which includes a different count from an earlier thread count: greedy output must
    // not depend on threads.
    private async Task<int> BenchOnceAsync(
        Arguments arguments, IReadOnlyList<string> args, int? threads, string prompt, ChatTurn[] turns, GenerationOptions generation, int runs, int warmup, int? replyTokens, CancellationToken cancellationToken)
    {
        long start = Stopwatch.GetTimestamp();
        TernaryModel model = await LoadAsync(arguments, cancellationToken, threads).ConfigureAwait(false);
        await using System.Runtime.CompilerServices.ConfiguredAsyncDisposable disposeModel = model.ConfigureAwait(false);
        TimeSpan load = Stopwatch.GetElapsedTime(start);
        int promptTokens = model.PromptTokenCount(turns);

        // Decision 58: past the end token to --max-tokens, so the reference can be run to exactly the same length.
        bool ignoreEnd = arguments.Has("ignore-end");
        var measured = new List<(Reply Reply, long PeakBytes)>();
        for (int i = 0; i < warmup + runs; i++)
        {
            using var sampler = new PeakMemorySampler();
            Reply reply = await GenerateAsync(model, turns, generation, write: false, ignoreEnd, cancellationToken).ConfigureAwait(false);
            long peak = await sampler.StopAsync().ConfigureAwait(false);
            if (reply.Tokens < 2)
            {
                throw new UsageException("The reply was shorter than 2 tokens, too short to time generation. Use another --prompt.");
            }

            if (i >= warmup)
            {
                measured.Add((reply, peak));
                if (reply.Tokens != (replyTokens ?? measured[0].Reply.Tokens))
                {
                    await Line(error, "minmini: greedy runs produced different token counts, so they are not comparable. Nothing more was reported.", cancellationToken).ConfigureAwait(false);
                    return -1;
                }
            }
        }

        await Line(output, BenchReport(model, args, prompt == DefaultBenchPrompt, ignoreEnd, load, warmup, promptTokens, measured), cancellationToken).ConfigureAwait(false);
        return measured[0].Reply.Tokens;
    }

    private static string BenchReport(TernaryModel model, IReadOnlyList<string> args, bool defaultPrompt, bool ignoreEnd, TimeSpan load, int warmup, int promptTokens, List<(Reply Reply, long PeakBytes)> runs)
    {
        // The prompt is user text: the report, which is meant to be published, shows its length, not the text.
        var command = new List<string>();
        for (int i = 0; i < args.Count; i++)
        {
            // The report is meant to be shared, so it names neither the prompt nor local paths, which can hold a user
            // name (P4-R2 L4). A hub repository is shown as it is.
            string previous = i > 0 ? args[i - 1] : "";
            command.Add(
                previous is "--prompt" or "-p" ? $"<prompt, {args[i].Length} characters>"
                : previous is "--cache" ? "<cache folder>"
                : previous is "--model" or "-m" && !IsHub(args[i]) ? $"<file {Path.GetFileName(args[i])}>"
                : args[i]);
        }

        var report = new System.Text.StringBuilder();
        void Line(FormattableString text) => report.AppendLine(text.ToString(CultureInfo.InvariantCulture));
        Line($"minmini bench {Version()}");
        Line($"model        {model.Info.Name}, kernel {model.Info.Kernel}, {model.Info.Threads} threads");
        Line($"machine      {RuntimeInformation.ProcessArchitecture}, {RuntimeInformation.OSDescription}, {Environment.ProcessorCount} logical processors, {RuntimeInformation.FrameworkDescription}");
        Line($"cpu features {KernelBenchmark.Features}");
        Line($"command      minmini {string.Join(' ', command)}{(defaultPrompt ? "  (default prompt)" : "")}");
        Line($"load         {load.TotalSeconds:0.00} s (one load)");
        Line($"runs         {runs.Count} measured, {warmup} warm-up discarded; greedy{(ignoreEnd ? ", end token ignored" : "")}; prompt {promptTokens} tokens; reply {runs[0].Reply.Tokens} tokens each");
        Line($"{"",-27}{"median",10}{"min",10}{"max",10}{"spread",9}");
        Stat(report, "first token (s)", runs.Select(r => r.Reply.FirstToken.TotalSeconds), "0.000");
        Stat(report, "prompt (tok/s)", runs.Select(r => promptTokens / r.Reply.FirstToken.TotalSeconds), "0.00");
        Stat(report, "generation (tok/s)", runs.Select(r => r.Reply.GenerationSpeed), "0.00");
        Stat(report, "peak memory (MB)", runs.Select(r => r.PeakBytes / 1_000_000.0), "0");
        Line($"prompt speed is prompt tokens over the time to the first reply token, which includes that token's output head and sampling");
        Line($"kernel speed is measured separately: minmini bench --kernels");
        Line($"peak memory is the process working set, sampled every {PeakMemorySampler.Interval.TotalMilliseconds:0} ms; record the CPU model by hand");
        if (runs.Count < 10)
        {
            Line($"note         fewer than 10 measured runs: not a publishable result under ADR-003");
        }

        return report.ToString().TrimEnd();
    }

    // One row of the bench table. Each value keeps a space before it however wide it is: a run of a few microseconds on
    // a tiny model gives speeds of a million tokens a second, which once ran into the next column (PB-T05).
    internal static void Stat(System.Text.StringBuilder report, string label, IEnumerable<double> values, string format)
    {
        double[] sorted = [.. values.Order()];
        double median = sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[(sorted.Length / 2) - 1] + sorted[sorted.Length / 2]) / 2;
        double spread = median > 0 ? (sorted[^1] - sorted[0]) / median : 0;
        static string Column(double value, string format, int width) => (" " + value.ToString(format, CultureInfo.InvariantCulture)).PadLeft(width);
        report.AppendLine(CultureInfo.InvariantCulture, $"{label,-27}{Column(median, format, 10)}{Column(sorted[0], format, 10)}{Column(sorted[^1], format, 10)}{Column(spread, "0%", 9)}");
    }

    private async Task<Reply> GenerateAsync(TernaryModel model, IReadOnlyList<ChatTurn> turns, GenerationOptions options, bool write, bool ignoreEnd, CancellationToken cancellationToken)
    {
        long start = Stopwatch.GetTimestamp();
        long first = 0;
        long last = 0;
        int tokens = 0;
        await foreach (GeneratedToken token in model.GenerateAsync(turns, options, ignoreEnd, cancellationToken).ConfigureAwait(false))
        {
            last = Stopwatch.GetTimestamp();
            first = first == 0 ? last : first;

            // The flush item carries text but is not a new token (decision 43).
            tokens += token.IsFlush ? 0 : 1;
            if (write)
            {
                await Text(output, token.Text, cancellationToken).ConfigureAwait(false);
                await output.FlushAsync(cancellationToken).ConfigureAwait(false);
            }
        }

        long end = Stopwatch.GetTimestamp();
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
        await Line(error, $"kernel    {model.Info.Kernel}   threads {model.Info.Threads}", cancellationToken).ConfigureAwait(false);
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
                  --threads <n>       threads per token (default: one per logical processor)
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
                   minmini bench --kernels [--runs <n>] [--warmup <n>] [--threads <n,...>]

            Times greedy generation as in ADR-003: warm-up runs are discarded, then median, min, max and spread of
            the measured runs. Publish only results from at least 10 runs on mains power with nothing else heavy running.

              -m, --model <model>     a GGUF file, or a hub repository
              -p, --prompt <text>     the prompt (default: a fixed benchmark prompt)
                  --max-tokens <n>    tokens per run (default 64)
                  --runs <n>          measured runs (default 10)
                  --warmup <n>        discarded runs first (default 1)
                  --threads <n,...>   thread counts to compare, one report each (default: one per logical processor;
                                      with --kernels: 1 and one per logical processor)
                  --ignore-end        keep generating past the end token, so every run is --max-tokens long
                                      unless the context fills first (to match another engine's run of the same
                                      length)
                  --kernels           time each kernel alone (ns per matrix-vector product) on the official
                                      model's shapes and its output head instead of generation; needs
                                      no model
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

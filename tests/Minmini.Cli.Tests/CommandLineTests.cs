using System.Security.Cryptography;
using System.Text.RegularExpressions;
using Minmini.Testing;
using Minmini.Tokenizer;
using Xunit;

namespace Minmini.Cli.Tests;

/// <summary>P4-T03: the run, verify and bench commands, in process, on the tiny synthetic model.</summary>
public sealed class CommandLineTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"minmini-{Guid.NewGuid():N}.gguf");
    private readonly ModelManifest _manifest;
    private readonly StringWriter _output = new();
    private readonly StringWriter _error = new();
    private ModelSource? _loaded;

    public CommandLineTests()
    {
        byte[] bytes = GgufBuilder.TinyChatModel().Build();
        File.WriteAllBytes(_path, bytes);
        _manifest = new ModelManifest([new("Tiny test model", Convert.ToHexStringLower(SHA256.HashData(bytes)), PreTokenizer.Llama3, ChatFormat.BitNetB158, bytes.Length)]);
    }

    public void Dispose()
    {
        File.Delete(_path);
        _output.Dispose();
        _error.Dispose();
    }

    // The tiny model is in a test manifest, so loads go through the internal path; anything else uses the real one.
    private Task<int> Run(params string[] args) => Run(TestContext.Current.CancellationToken, args);

    private Task<int> Run(CancellationToken cancellationToken, params string[] args) =>
        new CommandLine(
            (source, options, c) =>
            {
                _loaded = source;
                return source.FilePath == _path ? TernaryModel.LoadAsync(_path, options, _manifest, c) : TernaryModel.LoadAsync(source, options, c);
            },
            _output,
            _error).RunAsync(args, cancellationToken);

    private async Task<string> ModelText(string prompt, int maxTokens)
    {
        await using TernaryModel model = await TernaryModel.LoadAsync(_path, null, _manifest, TestContext.Current.CancellationToken);
        var text = new System.Text.StringBuilder();
        await foreach (GeneratedToken token in model.GenerateAsync([new(ChatTurnRole.User, prompt)], new GenerationOptions { Sampling = SamplingOptions.Greedy, MaxTokens = maxTokens }, TestContext.Current.CancellationToken))
        {
            text.Append(token.Text);
        }

        return text.ToString();
    }

    [Fact]
    public async Task Run_prints_the_reply_on_standard_output_and_status_on_standard_error()
    {
        Assert.Equal(CommandLine.Success, await Run("run", "-m", _path, "-p", "Hi there", "--temperature", "0", "--max-tokens", "6"));
        Assert.Equal(await ModelText("Hi there", 6) + Environment.NewLine, _output.ToString());
        string status = _error.ToString();
        Assert.Contains("model     Tiny test model", status, StringComparison.Ordinal);
        Assert.Contains("verify    sha256 ok   metadata ok", status, StringComparison.Ordinal);
        Assert.Contains($"kernel    {Minmini.Kernels.KernelSelector.Select().Name}", status, StringComparison.Ordinal);
        Assert.Matches(@"output    (1 token|\d+ tokens)    ", status);
        Assert.DoesNotContain("Hi there", status, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Quiet_prints_only_the_reply()
    {
        Assert.Equal(CommandLine.Success, await Run("run", "--model", _path, "--prompt", "Hi", "--seed", "3", "--max-tokens", "4", "-q", "--system", "Be brief."));
        Assert.Empty(_error.ToString());
        Assert.NotEmpty(_output.ToString());
    }

    [Fact]
    public async Task Verify_passes_a_good_model()
    {
        Assert.Equal(CommandLine.Success, await Run("verify", "-m", _path));
        Assert.Contains("verify    sha256 ok   metadata ok", _error.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Verify_reports_a_broken_file_by_its_code()
    {
        string broken = _path + ".broken.gguf";
        await File.WriteAllBytesAsync(broken, [0x47, 0x47, 0x55, 0x46, 9, 0, 0, 0], TestContext.Current.CancellationToken);
        try
        {
            Assert.Equal(CommandLine.Failed, await Run("verify", "-m", broken));
            Assert.Matches(@"^error MN1\d{3}: ", _error.ToString());
        }
        finally
        {
            File.Delete(broken);
        }
    }

    [Fact]
    public async Task An_unknown_hub_repository_is_mn5001()
    {
        Assert.Equal(CommandLine.Failed, await Run("verify", "-m", "someone/other-model", "--cache", Path.GetTempPath()));
        Assert.StartsWith("error MN5001: ", _error.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_model_file_that_does_not_exist_is_mn1009()
    {
        Assert.Equal(CommandLine.Failed, await Run("verify", "-m", Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf")));
        Assert.StartsWith("error MN1009: ", _error.ToString(), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("microsoft/bitnet-b1.58-2B-4T-gguf", true)]
    [InlineData("models/model.gguf", false)]
    [InlineData("./owner/name", false)]
    [InlineData("/owner/name", false)]
    [InlineData("a/b/c", false)]
    [InlineData("model.gguf", false)]
    public void A_model_argument_is_a_file_or_a_hub_repository(string model, bool hub) =>
        Assert.Equal(hub, CommandLine.Source(model).Repository is not null);

    [Fact]
    public async Task An_existing_file_wins_over_the_hub_form()
    {
        Assert.Equal(CommandLine.Success, await Run("verify", "-m", _path));
        Assert.Equal(_path, _loaded?.FilePath);
    }

    // P4-R1 m7: a relative owner/name path is the hub form unless a file exists there, which then wins.
    [Fact]
    public void An_existing_relative_owner_name_file_is_a_file()
    {
        string folder = $"minmini-{Guid.NewGuid():N}";
        string relative = $"{folder}/model";
        Assert.NotNull(CommandLine.Source(relative).Repository);
        Directory.CreateDirectory(folder);
        try
        {
            File.WriteAllBytes(relative, [1]);
            Assert.Equal(relative, CommandLine.Source(relative).FilePath);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // P4-R1 m4: every failure ends with a documented exit code, never a crash.
    [Theory]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData("a\0b")]
    public async Task An_empty_or_invalid_model_argument_is_a_usage_error(string model)
    {
        Assert.Equal(CommandLine.Usage, await Run("verify", "-m", model));
        Assert.Null(_loaded);
    }

    [Fact]
    public async Task A_closed_output_is_a_failure_not_a_crash()
    {
        using var closed = new ClosedWriter();
        int code = await new CommandLine((_, o, c) => TernaryModel.LoadAsync(_path, o, _manifest, c), closed, _error)
            .RunAsync(["run", "-m", _path, "-p", "Hi", "--max-tokens", "3", "--temperature", "0"], TestContext.Current.CancellationToken);
        Assert.Equal(CommandLine.Failed, code);
        Assert.Contains("could not write the output", _error.ToString(), StringComparison.Ordinal);
    }

    // P4-R2 L4: the bench report is meant to be shared, so it names no local path.
    [Fact]
    public async Task The_bench_report_names_no_local_path()
    {
        string cache = Path.Combine(Path.GetTempPath(), "secret-user", "cache");
        int code = await Run("bench", "-m", _path, "-p", "Hi", "--runs", "1", "--warmup", "0", "--max-tokens", "2", "--cache", cache);
        Assert.True(code == CommandLine.Success, _error.ToString());
        string report = _output.ToString();
        Assert.DoesNotContain(Path.GetDirectoryName(_path)!, report, StringComparison.Ordinal);
        Assert.DoesNotContain("secret-user", report, StringComparison.Ordinal);
        Assert.Contains($"<file {Path.GetFileName(_path)}>", report, StringComparison.Ordinal);
        Assert.Contains("<cache folder>", report, StringComparison.Ordinal);

        // ADR-003: a benchmark names its thread count.
        Assert.Matches($@"kernel {Minmini.Kernels.KernelSelector.Select().Name}, \d+ threads", report);
    }

    // P3-T06: one self-contained report per thread count, each with prompt speed; greedy output is the same on all.
    [Fact]
    public async Task Bench_compares_thread_counts_with_one_report_each()
    {
        int code = await Run("bench", "-m", _path, "-p", "Hi", "--runs", "1", "--warmup", "0", "--max-tokens", "2", "--threads", "1,2");
        Assert.True(code == CommandLine.Success, _error.ToString());
        string report = _output.ToString();
        Assert.Equal(2, System.Text.RegularExpressions.Regex.Count(report, "^minmini bench ", System.Text.RegularExpressions.RegexOptions.Multiline));
        string kernel = Minmini.Kernels.KernelSelector.Select().Name;
        Assert.Contains($"kernel {kernel}, 1 threads", report, StringComparison.Ordinal);
        Assert.Contains($"kernel {kernel}, 2 threads", report, StringComparison.Ordinal);
        Assert.Equal(2, System.Text.RegularExpressions.Regex.Count(report, @"^prompt \(tok/s\)\s+\d", System.Text.RegularExpressions.RegexOptions.Multiline));
        Assert.Matches(@"prompt \d+ tokens; reply 2 tokens each", report);
        Assert.DoesNotContain("not measured prompt speed", report, StringComparison.Ordinal);
    }

    // P3-T06: kernel speed alone, no model loaded; every setup checked against the scalar kernel on one thread.
    [Fact]
    public async Task Bench_kernels_times_every_shape_and_thread_count_without_a_model()
    {
        int code = await Run("bench", "--kernels", "--runs", "1", "--warmup", "0", "--threads", "1,2");
        Assert.True(code == CommandLine.Success, _error.ToString());
        Assert.Null(_loaded);
        string report = _output.ToString();
        Assert.StartsWith("minmini bench --kernels ", report, StringComparison.Ordinal);
        foreach (string shape in new[] { "2560 x 2560", "640 x 2560", "6912 x 2560", "2560 x 6912" })
        {
            Assert.Matches($@"scalar\s+\S.*{shape}\s+1\s+\d+", report);
            Assert.Matches($@"scalar\s+\S.*{shape}\s+2\s+\d+", report);
        }

        // P3-R3d: the output head too, under every head kernel this runtime runs.
        foreach (string kernel in KernelBenchmark.HeadKernels())
        {
            Assert.Matches($@"{kernel}\s+head\s+128256 x 2560\s+1\s+\d+", report);
            Assert.Matches($@"{kernel}\s+head\s+128256 x 2560\s+2\s+\d+", report);
        }

        Assert.DoesNotContain("OUTPUT DIFFERS", report, StringComparison.Ordinal);
        Assert.Contains("not a publishable result", report, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("-m", "x.gguf")]
    [InlineData("-p", "Hi")]
    [InlineData("--cache", "c")]
    public async Task Bench_kernels_refuses_model_options(string option, string value)
    {
        Assert.Equal(CommandLine.Usage, await Run("bench", "--kernels", option, value));
        Assert.Null(_loaded);
    }

    [Theory]
    [InlineData("0")]
    [InlineData("1,1")]
    [InlineData("1,")]
    [InlineData("one")]
    [InlineData("1;2")]
    public async Task Bench_refuses_a_bad_thread_list(string threads)
    {
        Assert.Equal(CommandLine.Usage, await Run("bench", "-m", _path, "-p", "Hi", "--runs", "1", "--threads", threads));
        Assert.Null(_loaded);
    }

    [Fact]
    public async Task The_thread_count_is_passed_on_and_reported()
    {
        Assert.Equal(CommandLine.Success, await Run("verify", "-m", _path, "--threads", "1"));
        Assert.Contains("threads 1", _error.ToString(), StringComparison.Ordinal);
    }

    private sealed class ClosedWriter : StringWriter
    {
        public override Task WriteAsync(ReadOnlyMemory<char> buffer, CancellationToken cancellationToken = default) => throw new IOException("Broken pipe");

        public override Task WriteLineAsync(ReadOnlyMemory<char> buffer, CancellationToken cancellationToken = default) => throw new IOException("Broken pipe");

        public override Task FlushAsync(CancellationToken cancellationToken) => throw new IOException("Broken pipe");
    }

    // Decision 58: --ignore-end makes every run --max-tokens long (unless the context fills first), and the report says so.
    [Fact]
    public async Task Bench_ignore_end_runs_to_max_tokens_and_says_so()
    {
        int code = await Run("bench", "-m", _path, "--runs", "2", "--warmup", "0", "--max-tokens", "12", "--ignore-end", "-p", "Hi");
        string shown = $"exit {code}\n--- stdout ---\n{_output}\n--- stderr ---\n{_error}";
        Assert.True(code == CommandLine.Success, shown);
        Assert.Contains("greedy, end token ignored;", _output.ToString(), StringComparison.Ordinal);
        Assert.Contains("reply 12 tokens each", _output.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Bench_kernels_refuses_ignore_end() =>
        Assert.Equal(CommandLine.Usage, await Run("bench", "--kernels", "--ignore-end"));

    [Fact]
    public async Task Bench_reports_median_min_max_and_spread()
    {
        int code = await Run("bench", "-m", _path, "--runs", "3", "--warmup", "1", "--max-tokens", "4", "-p", "secret prompt text");
        string report = _output.ToString();

        // This test failed once in a full-suite run without saying why (PB-T05): show the whole output if it does again.
        string shown = $"exit {code}\n--- stdout ---\n{report}\n--- stderr ---\n{_error}";
        Assert.True(code == CommandLine.Success, shown);
        Assert.Contains("runs         3 measured, 1 warm-up discarded; greedy;", report, StringComparison.Ordinal);
        Assert.True(Regex.IsMatch(report, @"generation \(tok/s\)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+\d+%"), shown);
        Assert.Contains("first token (s)", report, StringComparison.Ordinal);
        Assert.Contains("peak memory (MB)", report, StringComparison.Ordinal);
        Assert.Contains($"cpu features {KernelBenchmark.Features}", report, StringComparison.Ordinal);
        Assert.Contains("fewer than 10 measured runs", report, StringComparison.Ordinal);
        Assert.Contains("<prompt, 18 characters>", report, StringComparison.Ordinal);
        Assert.DoesNotContain("secret prompt text", report, StringComparison.Ordinal);
    }

    // PB-T05: a tiny model's run of a few microseconds gives a speed wider than its column; it must not run into the next.
    [Fact]
    public void A_value_wider_than_its_column_stays_separate()
    {
        var report = new System.Text.StringBuilder();
        CommandLine.Stat(report, "generation (tok/s)", [4998.33, 2806.62, 1153846.15], "0.00");
        CommandLine.Stat(report, "first token (s)", [0.004, 0.003, 0.007], "0.000");
        string[] rows = report.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        Assert.Equal(["generation", "(tok/s)", "4998.33", "2806.62", "1153846.15", "23028%"], rows[0].Split(' ', StringSplitOptions.RemoveEmptyEntries));
        Assert.Equal("first token (s)                 0.004     0.003     0.007     100%", rows[1]);
    }

    [Theory]
    [InlineData]
    [InlineData("launch")]
    [InlineData("run", "-p", "Hi")]
    [InlineData("run", "-m", "x.gguf", "-p", "Hi", "--max-tokens", "zero")]
    [InlineData("run", "-m", "x.gguf", "-p", "Hi", "--max-tokens", "0")]
    [InlineData("run", "-m", "x.gguf", "-p", "Hi", "--temperature", "-1")]
    [InlineData("run", "-m", "x.gguf", "-p", "Hi", "--colour")]
    [InlineData("run", "-m", "x.gguf", "-m", "y.gguf", "-p", "Hi")]
    [InlineData("run", "-m", "x.gguf", "-p")]
    [InlineData("run", "-m", "x.gguf", "stray")]
    [InlineData("bench", "-m", "x.gguf", "--runs", "0")]
    [InlineData("verify", "-m", "x.gguf", "-p", "Hi")]
    [InlineData("run", "-m", "x.gguf", "-p", "Hi", "--threads", "0")]
    [InlineData("run", "-m", "x.gguf", "-p", "Hi", "--threads", "100000")]
    public async Task A_wrong_command_line_is_a_usage_error_without_loading(params string[] args)
    {
        Assert.Equal(CommandLine.Usage, await Run(args));
        Assert.StartsWith("minmini: ", _error.ToString(), StringComparison.Ordinal);
        Assert.Contains("minmini --help", _error.ToString(), StringComparison.Ordinal);
        Assert.Null(_loaded);
    }

    [Theory]
    [InlineData("--help")]
    [InlineData("run", "--help")]
    [InlineData("verify", "-h")]
    [InlineData("bench", "--help")]
    public async Task Help_is_printed_and_succeeds(params string[] args)
    {
        Assert.Equal(CommandLine.Success, await Run(args));
        Assert.StartsWith("Usage: minmini", _output.ToString(), StringComparison.Ordinal);
    }

    // P4-R3c: `help <command>` is that command's help, not the general one.
    [Theory]
    [InlineData("run", "Usage: minmini run")]
    [InlineData("bench", "Usage: minmini bench")]
    public async Task Help_with_a_command_prints_that_command(string command, string usage)
    {
        Assert.Equal(CommandLine.Success, await Run("help", command));
        Assert.StartsWith(usage, _output.ToString(), StringComparison.Ordinal);
    }

    // P4-R3c: --help as an option's value is that value, here the prompt, not a request for help.
    [Fact]
    public async Task Help_as_a_prompt_is_a_prompt()
    {
        Assert.Equal(CommandLine.Success, await Run("run", "-m", _path, "-p", "--help", "--max-tokens", "2", "--temperature", "0"));
        Assert.DoesNotContain("Usage:", _output.ToString(), StringComparison.Ordinal);
        Assert.NotNull(_loaded);
    }

    // P4-R2 I9: a stray argument may be a prompt word that lost its -p, so it is not repeated.
    [Fact]
    public async Task A_stray_argument_is_not_repeated()
    {
        Assert.Equal(CommandLine.Usage, await Run("run", "-m", "x.gguf", "-p", "Hi", "secretword"));
        Assert.DoesNotContain("secretword", _error.ToString(), StringComparison.Ordinal);
    }

    // P4-R1 n6: a missing owner/name path is read as a hub repository, as Source's documentation now says.
    [Fact]
    public void A_missing_owner_name_path_is_a_hub_repository() =>
        Assert.Equal("data/model", CommandLine.Source("data/model").Repository);

    [Fact]
    public async Task Version_is_printed()
    {
        Assert.Equal(CommandLine.Success, await Run("--version"));
        Assert.NotEmpty(_output.ToString().Trim());
    }

    [Fact]
    public async Task Cancelling_exits_with_130()
    {
        using var cancel = new CancellationTokenSource();
        await cancel.CancelAsync();
        Assert.Equal(CommandLine.Cancelled, await Run(cancel.Token, "run", "-m", _path, "-p", "Hi"));
        Assert.Contains("cancelled", _error.ToString(), StringComparison.Ordinal);
    }
}

using Xunit;

namespace Minmini.Core.Tests;

/// <summary>P3-T05: rows split across worker threads run exactly once each, whatever the split.</summary>
public sealed class RowWorkersTests
{
    // Counts how many times each row ran, and can fail on one row.
    private sealed class CountingJob(int rows, int failAt = -1) : RowJob
    {
        public int[] Runs { get; } = new int[rows];

        protected override void Run(int start, int end)
        {
            for (int r = start; r < end; r++)
            {
                Interlocked.Increment(ref Runs[r]);
                if (r == failAt)
                {
                    throw new InvalidOperationException("row failed");
                }
            }
        }
    }

    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(1, 1, 1000)]
    [InlineData(2, 1, 7)]
    [InlineData(3, 1, 1000)]
    [InlineData(8, 1, 1)]
    [InlineData(8, 64, 1000)]
    [InlineData(8, 64, 63)]
    [InlineData(5, 3, 128_256)]
    public void Every_row_runs_exactly_once(int threads, int minimumRows, int rows)
    {
        using var workers = new RowWorkers(threads, minimumRows);
        var job = new CountingJob(rows);
        for (int repeat = 0; repeat < 20; repeat++)
        {
            Array.Clear(job.Runs);
            workers.Run(job, rows);
            Assert.All(job.Runs, count => Assert.Equal(1, count));
        }
    }

    [Fact]
    public void A_failing_row_is_rethrown_once_every_worker_has_stopped_and_the_job_can_run_again()
    {
        using var workers = new RowWorkers(4, 1);
        var job = new CountingJob(100, failAt: 37);
        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => workers.Run(job, 100));
        Assert.Equal("row failed", ex.Message);

        // The rest of the failing chunk is skipped (its output is discarded with the product); no row runs twice,
        // and nothing still runs once the exception is out.
        int[] seen = [.. job.Runs];
        Assert.Equal(1, seen[37]);
        Assert.All(seen, count => Assert.InRange(count, 0, 1));
        Thread.Sleep(50);
        Assert.Equal(seen, job.Runs);

        var good = new CountingJob(100);
        workers.Run(good, 100);
        Assert.All(good.Runs, count => Assert.Equal(1, count));
    }

    [Fact]
    public void Several_callers_share_one_set_of_workers()
    {
        using var workers = new RowWorkers(4, 1);
        var failures = new System.Collections.Concurrent.ConcurrentQueue<Exception>();
        Thread[] callers =
        [
            .. Enumerable.Range(0, 6).Select(_ => new Thread(() =>
            {
                try
                {
                    var job = new CountingJob(500);
                    for (int repeat = 0; repeat < 50; repeat++)
                    {
                        Array.Clear(job.Runs);
                        workers.Run(job, 500);
                        Assert.All(job.Runs, count => Assert.Equal(1, count));
                    }
                }
#pragma warning disable CA1031 // Collected and asserted on the test thread.
                catch (Exception ex)
#pragma warning restore CA1031
                {
                    failures.Enqueue(ex);
                }
            })),
        ];

        Array.ForEach(callers, c => c.Start());
        Array.ForEach(callers, c => c.Join());
        Assert.Empty(failures);
    }

    // Records the threads that ran chunks; each chunk waits a little so idle workers can claim the rest.
    private sealed class ThreadRecordingJob : RowJob
    {
        public System.Collections.Concurrent.ConcurrentDictionary<int, bool> Threads { get; } = new();

        protected override void Run(int start, int end)
        {
            Threads[Environment.CurrentManagedThreadId] = true;
            Thread.Sleep(5);
        }
    }

    [Fact]
    public void The_rows_really_run_on_several_threads()
    {
        using var workers = new RowWorkers(4, 1);
        var job = new ThreadRecordingJob();
        workers.Run(job, 64);
        Assert.True(job.Threads.Count > 1, $"ran on {job.Threads.Count} thread(s)");
        Assert.Contains(Environment.CurrentManagedThreadId, job.Threads.Keys);
    }

    [Fact]
    public void One_thread_runs_everything_on_the_caller()
    {
        var job = new ThreadRecordingJob();
        RowWorkers.Single.Run(job, 64);
        Assert.Equal([Environment.CurrentManagedThreadId], job.Threads.Keys);
    }

    // PB-T04: a job may set its own minimum rows per chunk (attention); the set's own minimum does not apply then.
    [Fact]
    public void A_job_minimum_above_its_rows_runs_everything_on_the_caller()
    {
        using var workers = new RowWorkers(4, 1);
        var job = new ThreadRecordingJob();
        workers.Run(job, 20, minimumRows: 21);
        Assert.Equal([Environment.CurrentManagedThreadId], job.Threads.Keys);
    }

    [Fact]
    public void A_job_minimum_below_the_sets_minimum_still_splits()
    {
        using var workers = new RowWorkers(4, minimumRows: 64);
        var job = new ThreadRecordingJob();
        workers.Run(job, 20, minimumRows: 1);
        Assert.True(job.Threads.Count > 1, $"ran on {job.Threads.Count} thread(s)");
    }

    [Theory]
    [InlineData(3, 1, 20)]
    [InlineData(4, 2, 320)]
    [InlineData(8, 7, 9_320)]
    public void Every_row_runs_exactly_once_with_a_job_minimum(int threads, int minimumRows, int rows)
    {
        using var workers = new RowWorkers(threads);
        var job = new CountingJob(rows);
        workers.Run(job, rows, minimumRows);
        Assert.All(job.Runs, count => Assert.Equal(1, count));
    }

    [Fact]
    public void A_job_minimum_below_one_is_refused()
    {
        using var workers = new RowWorkers(2);
        Assert.Throws<ArgumentOutOfRangeException>(() => workers.Run(new CountingJob(4), 4, minimumRows: 0));
    }

    // P3-R2 L1, L2: no threads until a product needs them; idle workers end; a disposed set ends its workers.
    [Fact]
    public void Workers_start_when_first_needed()
    {
        using var workers = new RowWorkers(4, 1);
        Assert.Equal(0, workers.LiveWorkers);
        workers.Run(new CountingJob(100), 100);
        Assert.Equal(3, workers.LiveWorkers);
    }

    [Fact]
    public void Idle_workers_end_and_start_again_when_work_returns()
    {
        using var workers = new RowWorkers(4, 1, idleTimeout: TimeSpan.FromMilliseconds(100));
        workers.Run(new CountingJob(100), 100);
        Assert.True(Eventually(() => workers.LiveWorkers == 0), $"{workers.LiveWorkers} workers still alive");

        var job = new ThreadRecordingJob();
        workers.Run(job, 64);
        Assert.True(job.Threads.Count > 1, $"ran on {job.Threads.Count} thread(s)");
    }

    [Fact]
    public void Disposing_ends_the_workers()
    {
        var workers = new RowWorkers(4, 1);
        workers.Run(new CountingJob(100), 100);
        workers.Dispose();
        Assert.True(Eventually(() => workers.LiveWorkers == 0), $"{workers.LiveWorkers} workers still alive");
    }

    private static bool Eventually(Func<bool> condition)
    {
        var deadline = System.Diagnostics.Stopwatch.StartNew();
        while (!condition())
        {
            if (deadline.Elapsed > TimeSpan.FromSeconds(10))
            {
                return false;
            }

            Thread.Sleep(20);
        }

        return true;
    }

    [Fact]
    public void Disposed_workers_still_finish_on_the_caller()
    {
        var workers = new RowWorkers(4, 1);
        workers.Dispose();
        var job = new CountingJob(100);
        workers.Run(job, 100);
        Assert.All(job.Runs, count => Assert.Equal(1, count));
    }

    [Fact]
    public void A_split_product_allocates_nothing_in_steady_state()
    {
        using var workers = new RowWorkers(4, 1);
        var job = new CountingJob(1000);
        workers.Run(job, 1000);
        WarmUp.WaitOnce(workers);
        Assert.Equal(0, WarmUp.QuietestBatch(() => workers.Run(job, 1000)));
    }
}

/// <summary>P3 security review S-1: a refused worker thread does not leave the job in the shared list.</summary>
public sealed class RowWorkersThreadFailureTests
{
    private sealed class CountingJob : RowJob
    {
        public int Rows;

        protected override void Run(int start, int end) => Interlocked.Add(ref Rows, end - start);
    }

    [Fact]
    public void A_refused_thread_fails_the_product_and_releases_the_job()
    {
        int created = 0;
        using var workers = new RowWorkers(4, minimumRows: 1, createThread: start =>
            ++created == 2 ? throw new InvalidOperationException("thread refused") : new Thread(start));
        WeakReference weak = RunUntilRefused(workers);

        // The next product starts the missing workers and completes normally.
        var next = new CountingJob();
        workers.Run(next, 100);
        Assert.Equal(100, next.Rows);

        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        Assert.False(weak.IsAlive, "The failed job is still referenced by the workers.");
    }

    // Separate and not inlined, so no local of the test keeps the failed job alive.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference RunUntilRefused(RowWorkers workers)
    {
        var job = new CountingJob();
        Assert.Throws<InvalidOperationException>(() => workers.Run(job, 100));
        return new WeakReference(job);
    }
}

/// <summary>P3-T06: the kernel benchmark checks what it times.</summary>
public sealed class KernelBenchmarkTests
{
    [Fact]
    public void The_shapes_are_the_official_models_four_products()
    {
        Assert.Equal(
            [(2560, 2560), (640, 2560), (6912, 2560), (2560, 6912)],
            KernelBenchmark.OfficialShapes.Select(s => (s.Rows, s.Inputs)));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void Every_timing_matches_the_scalar_kernel_and_has_one_value_per_run(int threads)
    {
        var shape = new KernelBenchmark.Shape("test", 300, 256);
        KernelBenchmark.Timing timing = KernelBenchmark.Measure("scalar", shape, threads, warmup: 1, runs: 4, TimeSpan.FromMilliseconds(1), TestContext.Current.CancellationToken);
        Assert.True(timing.MatchesScalar);
        Assert.Equal(4, timing.Nanoseconds.Count);
        Assert.All(timing.Nanoseconds, ns => Assert.True(ns > 0));
        Assert.Equal(threads, timing.Threads);
    }

    [Fact]
    public void Scalar_is_always_offered() => Assert.Equal("scalar", KernelBenchmark.Kernels()[^1]);

    // P3 code review C-4: a kernel that differs from scalar is reported, not timed as if valid.
    private sealed class OffByOneKernel : Minmini.Kernels.ITernaryKernel
    {
        private readonly Minmini.Kernels.ScalarTernaryKernel _scalar = new();

        public string Name => "off-by-one";

        public void MultiplyRows(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, Span<int> output)
        {
            _scalar.MultiplyRows(packedRows, activations, output);
            output[^1]++;
        }

        public void MultiplyRowsBatch(ReadOnlySpan<byte> packedRows, ReadOnlySpan<sbyte> activations, int tokens, Span<int> output) =>
            throw new NotSupportedException();
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void A_kernel_that_differs_from_scalar_is_reported(int threads)
    {
        KernelBenchmark.Timing timing = KernelBenchmark.Measure(new OffByOneKernel(), new KernelBenchmark.Shape("test", 300, 256), threads, warmup: 0, runs: 1, TimeSpan.FromMilliseconds(1), TestContext.Current.CancellationToken);
        Assert.False(timing.MatchesScalar);
        Assert.Equal("off-by-one", timing.Kernel);
    }

    // P3-R3d: the output head, timed like the ternary kernels and checked by its float bits.
    [Fact]
    public void The_head_shape_is_the_official_vocabulary_by_embedding() =>
        Assert.Equal((128_256, 2560), (KernelBenchmark.HeadShape.Rows, KernelBenchmark.HeadShape.Inputs));

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void Every_head_kernel_matches_scalar_and_has_one_value_per_run(int threads)
    {
        // One set of inputs shared by every kernel, as the CLI does.
        KernelBenchmark.HeadInputs inputs = KernelBenchmark.PrepareHead(new KernelBenchmark.Shape("head", 300, 100));
        Assert.Equal("scalar", KernelBenchmark.HeadKernels()[^1]);
        foreach (string kernel in KernelBenchmark.HeadKernels())
        {
            KernelBenchmark.Timing timing = KernelBenchmark.MeasureHead(kernel, inputs, threads, warmup: 1, runs: 4, TimeSpan.FromMilliseconds(1), TestContext.Current.CancellationToken);
            Assert.True(timing.MatchesScalar, kernel);
            Assert.Equal(4, timing.Nanoseconds.Count);
            Assert.All(timing.Nanoseconds, ns => Assert.True(ns > 0));
            Assert.Equal(kernel, timing.Kernel);
        }
    }

    // The synthetic halves cover every biased exponent from 0 (subnormals) to 14, both signs, and nothing at 1 or above,
    // so a conversion bug for any exponent the official embedding uses shows up as different bits.
    [Fact]
    public void Head_data_covers_every_exponent_below_one()
    {
        KernelBenchmark.HeadInputs inputs = KernelBenchmark.PrepareHead(new KernelBenchmark.Shape("head", 300, 100));
        ushort[] bits = [.. inputs.Rows.Select(BitConverter.HalfToUInt16Bits)];
        int[] exponents = [.. bits.Select(b => (b >> 10) & 0x1F).Distinct().Order()];
        Assert.Equal(Enumerable.Range(0, 15), exponents);
        Assert.Contains(bits, b => (b & 0x8000) != 0);
        Assert.Contains(bits, b => (b & 0x8000) == 0);
    }

    // One sum's sign flipped: always different bits, even when the sum is 0 and -0 equals it as a float.
    private sealed class SignFlipHeadKernel : Minmini.Kernels.IHalfMatrixKernel
    {
        private readonly Minmini.Kernels.ScalarHalfMatrixKernel _scalar = new();

        public string Name => "sign-flip";

        public void MultiplyRows(ReadOnlySpan<Half> rows, ReadOnlySpan<float> x, Span<float> output)
        {
            _scalar.MultiplyRows(rows, x, output);
            output[^1] = -output[^1];
        }

        public void MultiplyRows(ReadOnlySpan<Half> rows, int stride, ReadOnlySpan<float> x, Span<float> output) =>
            _scalar.MultiplyRows(rows, stride, x, output);

        public void AccumulateScaled(ReadOnlySpan<Half> row, float scale, Span<float> output) =>
            _scalar.AccumulateScaled(row, scale, output);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void A_head_kernel_that_differs_from_scalar_is_reported(int threads)
    {
        KernelBenchmark.Timing timing = KernelBenchmark.MeasureHead(new SignFlipHeadKernel(), KernelBenchmark.PrepareHead(new KernelBenchmark.Shape("head", 300, 100)), threads, warmup: 0, runs: 1, TimeSpan.FromMilliseconds(1), TestContext.Current.CancellationToken);
        Assert.False(timing.MatchesScalar);
        Assert.Equal("sign-flip", timing.Kernel);
    }
}

/// <summary>
/// The first time a thread waits for a worker, the runtime sets up its lock and wait state once (measured 19 Nov 2026:
/// 128 bytes on .NET 10, 512 on .NET 11, then 0 on every later wait). Whether a run waits depends on timing, so
/// allocation tests make the caller wait once, for certain, before they measure.
/// </summary>
internal static class WarmUp
{
    public static void WaitOnce(RowWorkers workers) => workers.Run(new SlowJob(), 64);

    /// <summary>
    /// Bytes allocated by the least-allocating of up to five batches of 100 steps. A cost paid on every step makes
    /// every batch allocate; a one-time cost the runtime pays on a rare timing under load (a first contended lock
    /// entry, a first compilation; seen about once in 20 full test runs, 19 Nov 2026) shows in one batch at most.
    /// </summary>
    public static long QuietestBatch(Action step)
    {
        long quietest = long.MaxValue;
        for (int batch = 0; batch < 5 && quietest != 0; batch++)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 100; i++)
            {
                step();
            }

            quietest = Math.Min(quietest, GC.GetAllocatedBytesForCurrentThread() - before);
        }

        return quietest;
    }

    // Every chunk sleeps, so the caller finishes its own chunks while workers still run theirs, and waits.
    private sealed class SlowJob : RowJob
    {
        protected override void Run(int start, int end) => Thread.Sleep(5);
    }
}

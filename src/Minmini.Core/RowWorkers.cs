using System.Runtime.ExceptionServices;

namespace Minmini;

/// <summary>
/// Splits the rows of one job across dedicated worker threads (P3-T05, decision 47): a ternary product or the output head
/// by output row, attention by (token, head) and the steps between the products by token (PB-T04). The calling generation thread works too, so <c>Threads</c> threads in all compute; one set serves
/// every generation of a model, so concurrent generations share the cores rather than multiplying threads.
/// </summary>
/// <remarks>
/// Each row is computed by the same code whichever thread runs it, and rows never combine, so results are bit for bit
/// those of one thread. Worker threads are dedicated (ADR-002): CPU-bound work never occupies the caller's
/// thread-pool threads. Steady state allocates nothing: jobs are reused, and only the job list's capacity grows.
/// Workers start when a product first needs them and end after <see cref="DefaultIdleTimeout"/> (by default) without work, so an idle or
/// forgotten model holds no threads, and the set can be collected once its model is (P3-R2 L1, L2).
/// </remarks>
internal sealed class RowWorkers : IDisposable
{
    /// <summary>
    /// Fewest rows worth handing to a thread: about 160,000 to 440,000 multiply-adds for the official model's rows of
    /// 2,560 to 6,912 inputs. An estimate, so the hand-off (tens of microseconds) stays small against the work.
    /// </summary>
    public const int DefaultMinimumRows = 64;

    // Chunks per thread, so a thread that starts late or runs slower is not left with a large share. An estimate.
    private const int ChunksPerThread = 4;

    /// <summary>
    /// How long a worker waits for work before it ends: long against the gap between two tokens (well under a second
    /// on the scalar kernel), short against a host keeping an idle model loaded. An estimate.
    /// </summary>
    public static readonly TimeSpan DefaultIdleTimeout = TimeSpan.FromSeconds(10);

    /// <summary>
    /// How long a worker, or a caller waiting for helpers, spins before it blocks: products within a token come tens of
    /// microseconds apart, and waking a blocked thread costs about as much as a small product (P3-R3b, decision 51).
    /// An estimate, checked with the chunk probe on the M3 Max.
    /// </summary>
    internal static readonly TimeSpan SpinTime = TimeSpan.FromMicroseconds(50);

    private static readonly long s_spinTicks = Math.Max(1, (long)(SpinTime.TotalSeconds * System.Diagnostics.Stopwatch.Frequency));

    private readonly List<RowJob> _jobs = new(8);
    private readonly int _minimumRows;
    private readonly TimeSpan _idleTimeout;
    private readonly Func<ThreadStart, Thread> _createThread;

    // Guarded by _jobs.
    private int _workers;
    private bool _stopping;

    // Threads blocked in Monitor.Wait, guarded by _jobs: pulses are sent only when someone is asleep. One monitor serves
    // posts and completions, so a pulse wakes every sleeper, not only the one it concerns (P3 review n3); a post
    // pulses only when someone sleeps, a completion only when the last helper leaves, and both sides spin first, so in
    // steady generation threads rarely sleep (decision 51). Kept: per-job signals would add state to every job.
    private int _sleeping;

    // Bumped under _jobs each time a job is posted; spinning workers watch it without the lock.
    private int _posted;

    /// <param name="threads">Threads in all, counting the caller; 1 runs everything on the caller.</param>
    /// <param name="minimumRows">Fewest rows per chunk; tests lower it so small models are split too.</param>
    /// <param name="idleTimeout">How long a worker waits for work before it ends; null means <see cref="DefaultIdleTimeout"/>.</param>
    /// <param name="createThread">Creates a worker thread; tests pass one that fails, as the operating system can.</param>
    public RowWorkers(int threads, int minimumRows = DefaultMinimumRows, TimeSpan? idleTimeout = null, Func<ThreadStart, Thread>? createThread = null)
    {
        _createThread = createThread ?? (start => new Thread(start));
        ArgumentOutOfRangeException.ThrowIfLessThan(threads, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(minimumRows, 1);
        Threads = threads;
        _minimumRows = minimumRows;
        _idleTimeout = idleTimeout ?? DefaultIdleTimeout;
    }

    /// <summary>Worker threads running now, not counting callers; for tests.</summary>
    internal int LiveWorkers
    {
        get
        {
            lock (_jobs)
            {
                return _workers;
            }
        }
    }

    /// <summary>One thread: everything runs on the caller, with no worker threads.</summary>
    public static RowWorkers Single { get; } = new(1);

    /// <summary>Threads in all, counting the caller.</summary>
    public int Threads { get; }

    /// <summary>Fewest rows per chunk for a product whose rows are about an embedding row long; tests lower it.</summary>
    public int MinimumRows => _minimumRows;

    /// <summary>Runs <paramref name="job"/> over <paramref name="rows"/> rows and returns once every row is done.</summary>
    public void Run(RowJob job, int rows) => Run(job, rows, _minimumRows);

    /// <summary>
    /// Runs <paramref name="job"/> over <paramref name="rows"/> rows, at least <paramref name="minimumRows"/> to a chunk,
    /// for jobs whose rows carry more or less work than a product row (attention, PB-T04).
    /// </summary>
    public void Run(RowJob job, int rows, int minimumRows)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(minimumRows, 1);
        int chunks = Math.Clamp(rows / minimumRows, 1, Threads * ChunksPerThread);
        job.Start(rows, chunks);
        bool shared = chunks > 1 && Threads > 1;
        if (shared)
        {
            lock (_jobs)
            {
                _jobs.Add(job);
                Volatile.Write(ref _posted, _posted + 1);
                if (_sleeping > 0)
                {
                    Monitor.PulseAll(_jobs);
                }

                // Workers that ended while idle are started again. Allocates only then, never in steady use.
                try
                {
                    while (!_stopping && _workers < Threads - 1)
                    {
                        // UnsafeStart: a worker serves every caller, so it must not carry the AsyncLocal values of the
                        // one that happened to start it (P3-R1 m2). Counted once started, so a failed start leaves the
                        // count true.
                        Thread worker = _createThread(Work);
                        worker.IsBackground = true;
                        worker.Name = "Minmini worker";
                        worker.UnsafeStart();
                        _workers++;
                    }
                }
                catch
                {
                    // The operating system refused a thread (a process or container limit). Take the job back before
                    // the error reaches the caller, so the list does not keep the failed generation's state alive
                    // (P3 security review S-1); workers already started may be in it, so wait them out.
                    _jobs.Remove(job);
                    while (job.Helpers > 0)
                    {
                        _sleeping++;
                        Monitor.Wait(_jobs);
                        _sleeping--;
                    }

                    throw;
                }
            }
        }

        job.Help();
        if (shared)
        {
            // Every chunk is claimed; wait for workers still running theirs. Once removed and with no helpers, no
            // worker can touch the job again, so the caller may reuse it at once. Removed first, so no worker joins
            // while the caller spins; helpers usually finish within the spin, sparing a block and a wake-up.
            lock (_jobs)
            {
                _jobs.Remove(job);
            }

            long end = SpinEnd();
            while (job.Helpers > 0 && Spinning(end))
            {
            }

            lock (_jobs)
            {
                while (job.Helpers > 0)
                {
                    _sleeping++;
                    Monitor.Wait(_jobs);
                    _sleeping--;
                }
            }
        }

        job.ThrowIfFailed();
    }

    /// <summary>Lets the worker threads end once no work is left. Products still running finish normally.</summary>
    public void Dispose()
    {
        lock (_jobs)
        {
            _stopping = true;
            Monitor.PulseAll(_jobs);
        }
    }

    private void Work()
    {
        // Look for work first; when there is none, spin for a new post, and only then sleep. A worker that finds a post
        // whose chunks are already taken looks again rather than sleeping, and one that finishes a job looks at once
        // for another already waiting (P3 review C2-2).
        while (true)
        {
            RowJob? job;
            int seen;
            lock (_jobs)
            {
                job = Next();
                seen = _posted;
                if (job is not null)
                {
                    job.Helpers++;
                }
                else if (_stopping)
                {
                    _workers--;
                    return;
                }
            }

            if (job is null)
            {
                long end = SpinEnd();
                while (Volatile.Read(ref _posted) == seen && !Volatile.Read(ref _stopping) && Spinning(end))
                {
                }

                if (Volatile.Read(ref _posted) != seen || Volatile.Read(ref _stopping))
                {
                    continue;
                }

                lock (_jobs)
                {
                    while ((job = Next()) is null)
                    {
                        // Ends when stopped, or when no work came for the idle timeout; Run starts it again if needed.
                        if (_stopping)
                        {
                            _workers--;
                            return;
                        }

                        _sleeping++;
                        bool woken = Monitor.Wait(_jobs, _idleTimeout);
                        _sleeping--;
                        if (!woken && Next() is null)
                        {
                            _workers--;
                            return;
                        }
                    }

                    job.Helpers++;
                }
            }

            job.Help();
            lock (_jobs)
            {
                // The waiting caller is the only thread this can concern, and only once the last helper leaves.
                if (--job.Helpers == 0 && _sleeping > 0)
                {
                    Monitor.PulseAll(_jobs);
                }
            }
        }
    }

    // Spin loops: a deadline SpinTime from now, then one short pause per check until it passes. Written as plain
    // loops at the call sites, not a delegate, so steady use allocates nothing. Whatever ends a spin is checked
    // again under the lock.
    private static long SpinEnd() => System.Diagnostics.Stopwatch.GetTimestamp() + s_spinTicks;

    private static bool Spinning(long end)
    {
        Thread.SpinWait(8);
        return System.Diagnostics.Stopwatch.GetTimestamp() < end;
    }

    // Called under the lock: the first job with chunks still unclaimed.
    private RowJob? Next()
    {
        foreach (RowJob job in _jobs)
        {
            if (job.HasWork)
            {
                return job;
            }
        }

        return null;
    }
}

/// <summary>A product split into row ranges for <see cref="RowWorkers"/>. Reused: one instance per scratch owner.</summary>
internal abstract class RowJob
{
    private int _rows;
    private int _chunks;
    private int _next;
    private Exception? _failure;

    private int _helpers;

    /// <summary>
    /// Workers inside <see cref="Help"/>; changed only under the <see cref="RowWorkers"/> lock, read without it by a
    /// spinning caller.
    /// </summary>
    internal int Helpers
    {
        get => Volatile.Read(ref _helpers);
        set => Volatile.Write(ref _helpers, value);
    }

    internal bool HasWork => Volatile.Read(ref _next) < _chunks;

    /// <summary>Computes rows <paramref name="start"/> to <paramref name="end"/> (exclusive).</summary>
    protected abstract void Run(int start, int end);

    internal void Start(int rows, int chunks)
    {
        _rows = rows;
        _chunks = chunks;
        _failure = null;
        Volatile.Write(ref _next, 0);
    }

    // Claims and runs chunks until none are left. Chunk boundaries depend only on the row and chunk counts.
    internal void Help()
    {
        int chunk;
        while ((chunk = Interlocked.Increment(ref _next) - 1) < _chunks)
        {
            try
            {
                Run((int)((long)_rows * chunk / _chunks), (int)((long)_rows * (chunk + 1) / _chunks));
            }
#pragma warning disable CA1031 // Carried to the caller, which rethrows it after every chunk has finished.
            catch (Exception ex)
#pragma warning restore CA1031
            {
                Interlocked.CompareExchange(ref _failure, ex, null);
            }
        }
    }

    internal void ThrowIfFailed()
    {
        if (_failure is { } failure)
        {
            ExceptionDispatchInfo.Throw(failure);
        }
    }
}

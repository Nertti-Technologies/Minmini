using System.Runtime.ExceptionServices;

namespace Minmini;

/// <summary>
/// Splits the rows of one product (a ternary matrix, the output head) across dedicated worker threads (P3-T05,
/// decision 47). The calling generation thread works too, so <c>Threads</c> threads in all compute; one set serves
/// every generation of a model, so concurrent generations share the cores rather than multiplying threads.
/// </summary>
/// <remarks>
/// Each row is computed by the same code whichever thread runs it, and rows never combine, so results are bit for bit
/// those of one thread. Worker threads are dedicated (ADR-002): CPU-bound work never occupies the caller's
/// thread-pool threads. Steady state allocates nothing: jobs are reused, and only the job list's capacity grows.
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

    private readonly List<RowJob> _jobs = new(8);
    private readonly int _minimumRows;
    private bool _stopping;

    /// <param name="threads">Threads in all, counting the caller; 1 runs everything on the caller.</param>
    /// <param name="minimumRows">Fewest rows per chunk; tests lower it so small models are split too.</param>
    public RowWorkers(int threads, int minimumRows = DefaultMinimumRows)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(threads, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(minimumRows, 1);
        Threads = threads;
        _minimumRows = minimumRows;
        for (int i = 1; i < threads; i++)
        {
            new Thread(Work) { IsBackground = true, Name = "Minmini worker" }.Start();
        }
    }

    /// <summary>One thread: everything runs on the caller, with no worker threads.</summary>
    public static RowWorkers Single { get; } = new(1);

    /// <summary>Threads in all, counting the caller.</summary>
    public int Threads { get; }

    /// <summary>Runs <paramref name="job"/> over <paramref name="rows"/> rows and returns once every row is done.</summary>
    public void Run(RowJob job, int rows)
    {
        int chunks = Math.Clamp(rows / _minimumRows, 1, Threads * ChunksPerThread);
        job.Start(rows, chunks);
        bool shared = chunks > 1 && Threads > 1;
        if (shared)
        {
            lock (_jobs)
            {
                _jobs.Add(job);
                Monitor.PulseAll(_jobs);
            }
        }

        job.Help();
        if (shared)
        {
            // Every chunk is claimed; wait for workers still running theirs. Once removed and with no helpers, no
            // worker can touch the job again, so the caller may reuse it at once.
            lock (_jobs)
            {
                _jobs.Remove(job);
                while (job.Helpers > 0)
                {
                    Monitor.Wait(_jobs);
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
        while (true)
        {
            RowJob? job;
            lock (_jobs)
            {
                while ((job = Next()) is null)
                {
                    if (_stopping)
                    {
                        return;
                    }

                    Monitor.Wait(_jobs);
                }

                job.Helpers++;
            }

            job.Help();
            lock (_jobs)
            {
                job.Helpers--;
                Monitor.PulseAll(_jobs);
            }
        }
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

    /// <summary>Workers inside <see cref="Help"/>; guarded by the <see cref="RowWorkers"/> lock.</summary>
    internal int Helpers { get; set; }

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

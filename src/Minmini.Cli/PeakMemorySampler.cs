namespace Minmini.Cli;

/// <summary>
/// Samples the process working set until stopped and returns the highest value seen. The operating systems differ in
/// whether they report a true peak, so sampling gives the same method everywhere; a peak shorter than the interval can
/// be missed.
/// </summary>
internal sealed class PeakMemorySampler : IDisposable
{
    public static readonly TimeSpan Interval = TimeSpan.FromMilliseconds(20);

    private readonly CancellationTokenSource _stop = new();
    private readonly Task<long> _sampling;

    public PeakMemorySampler() => _sampling = SampleAsync(_stop.Token);

    /// <summary>Stops sampling and returns the peak working set in bytes.</summary>
    public async Task<long> StopAsync()
    {
        await _stop.CancelAsync().ConfigureAwait(false);
        return await _sampling.ConfigureAwait(false);
    }

    public void Dispose()
    {
        _stop.Cancel();
        _stop.Dispose();
    }

    private static async Task<long> SampleAsync(CancellationToken cancellationToken)
    {
        long peak = Environment.WorkingSet;
        using var timer = new PeriodicTimer(Interval);
        try
        {
            while (await timer.WaitForNextTickAsync(cancellationToken).ConfigureAwait(false))
            {
                peak = Math.Max(peak, Environment.WorkingSet);
            }
        }
        catch (OperationCanceledException)
        {
            // Stopped: the final sample below closes the run.
        }

        return Math.Max(peak, Environment.WorkingSet);
    }
}

using System.Text;
using Minmini;
using Minmini.Cli;

// Replies can hold any character; the console's legacy code page would garble them.
Console.OutputEncoding = Encoding.UTF8;

using var cancel = new CancellationTokenSource();
ConsoleCancelEventHandler onCancel = (_, e) =>
{
    // The first Ctrl+C lets the command stop cleanly and report exit code 130; a second one, if a step is slow to
    // stop, is left to the runtime, which ends the process at once.
    if (!cancel.IsCancellationRequested)
    {
        e.Cancel = true;
        cancel.Cancel();
    }
};

Console.CancelKeyPress += onCancel;
try
{
    var commandLine = new CommandLine((source, options, cancellationToken) => TernaryModel.LoadAsync(source, options, cancellationToken), Console.Out, Console.Error);
    return await commandLine.RunAsync(args, cancel.Token).ConfigureAwait(false);
}
finally
{
    // Removed before the source is disposed, so a late Ctrl+C cannot touch a disposed source.
    Console.CancelKeyPress -= onCancel;
}

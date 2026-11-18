using System.Text;
using Minmini;
using Minmini.Cli;

// Replies can hold any character; the console's legacy code page would garble them.
Console.OutputEncoding = Encoding.UTF8;

using var cancel = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) =>
{
    // Let the command stop cleanly and report exit code 130, instead of the runtime killing the process.
    e.Cancel = true;
    cancel.Cancel();
};

var commandLine = new CommandLine((source, options, cancellationToken) => TernaryModel.LoadAsync(source, options, cancellationToken), Console.Out, Console.Error);
return await commandLine.RunAsync(args, cancel.Token).ConfigureAwait(false);

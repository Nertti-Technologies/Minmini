using System.Diagnostics;
using Minmini.Kernels;

namespace Minmini;

/// <summary>
/// Kernel speed for <c>minmini bench --kernels</c> (ADR-003: nanoseconds per matrix-vector product, per kernel, in
/// isolation; P3-T06). Synthetic ternary weights and int8 activations from a fixed seed, in the official model's
/// matrix shapes, split across threads exactly as generation splits them; and the output head on synthetic halves
/// (P3-R3d). Every timed setup must produce the same integers, or for the head the same float bits, as the scalar
/// kernel on one thread, or it is reported as not matching. Reached by the CLI through the
/// coupling note in Minmini.Core.csproj.
/// </summary>
internal static class KernelBenchmark
{
    /// <summary>One matrix shape: output rows by inputs per row.</summary>
    internal sealed record Shape(string Name, int Rows, int Inputs);

    /// <summary>One kernel, shape and thread count: nanoseconds per product for each measured run.</summary>
    internal sealed record Timing(string Kernel, Shape Shape, int Threads, IReadOnlyList<double> Nanoseconds, bool MatchesScalar);

    /// <summary>
    /// The four ternary product shapes of the official 2B model (embedding 2,560, 5 key/value heads of 128, feed-forward
    /// 6,912), from the published model configuration.
    /// </summary>
    public static IReadOnlyList<Shape> OfficialShapes { get; } =
    [
        new("q, o", 2560, 2560),
        new("k, v", 640, 2560),
        new("gate, up", 6912, 2560),
        new("down", 2560, 6912),
    ];

    /// <summary>The CPU features the runtime reports, for the report header.</summary>
    public static string Features => CpuFeatures.Detect().ToString();

    /// <summary>Names of the kernels this CPU can run, fastest first.</summary>
    public static IReadOnlyList<string> Kernels() => [.. Supported().Select(c => c.Name)];

    /// <summary>
    /// Times one kernel on one shape: <paramref name="warmup"/> discarded runs, then <paramref name="runs"/> runs of at
    /// least <paramref name="runLength"/> each, repeating the product enough times to fill it.
    /// </summary>
    public static Timing Measure(string kernel, Shape shape, int threads, int warmup, int runs, TimeSpan runLength, CancellationToken cancellationToken) =>
        Measure(Supported().First(c => c.Name == kernel).Create(), shape, threads, warmup, runs, runLength, cancellationToken);

    /// <summary>As above, for a given kernel instance; tests pass one that is wrong on purpose.</summary>
    internal static Timing Measure(ITernaryKernel chosen, Shape shape, int threads, int warmup, int runs, TimeSpan runLength, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(chosen);
        ArgumentNullException.ThrowIfNull(shape);
        (byte[] packed, sbyte[] activations) = Data(shape);
        int[] expected = new int[shape.Rows];
        new ScalarTernaryKernel().MultiplyRows(packed, activations, expected);

        int[] output = new int[shape.Rows];
        var job = new ProductJob(chosen, packed, activations, output, shape.Inputs / 4);
        return Time(chosen.Name, shape, job, () => output.AsSpan().SequenceEqual(expected), threads, warmup, runs, runLength, cancellationToken);
    }

    /// <summary>
    /// The output head of the official model (P3-R3d): the tied embedding, 128,256 vocabulary rows of 2,560 halves
    /// (656 MB), times float activations; from the published model configuration.
    /// </summary>
    public static Shape HeadShape { get; } = new("head", 128_256, 2560);

    /// <summary>Names of the head kernels this runtime can run, fastest first (decision 51).</summary>
    public static IReadOnlyList<string> HeadKernels() => [.. SupportedHeads().Select(k => k.Name)];

    /// <summary>Synthetic head inputs and the scalar kernel's result on them, built once by <see cref="PrepareHead"/>
    /// and shared by every head measurement (P3 top-up review 3, finding 1).</summary>
    public sealed record HeadInputs(Shape Shape, Half[] Rows, float[] X, float[] Expected);

    /// <summary>
    /// Builds the head inputs for a shape. For <see cref="HeadShape"/> this holds 656 MB of rows plus 1 MB of results;
    /// worst case, the shape's rows x inputs halves of memory and one scalar product of time.
    /// </summary>
    public static HeadInputs PrepareHead(Shape shape)
    {
        ArgumentNullException.ThrowIfNull(shape);
        (Half[] rows, float[] x) = HeadData(shape);
        float[] expected = new float[shape.Rows];
        new ScalarHalfMatrixKernel().MultiplyRows(rows, x, expected);
        return new HeadInputs(shape, rows, x, expected);
    }

    /// <summary>Times one head kernel, as <see cref="Measure(string, Shape, int, int, int, TimeSpan, CancellationToken)"/> does a ternary one.</summary>
    public static Timing MeasureHead(string kernel, HeadInputs inputs, int threads, int warmup, int runs, TimeSpan runLength, CancellationToken cancellationToken) =>
        MeasureHead(SupportedHeads().First(k => k.Name == kernel), inputs, threads, warmup, runs, runLength, cancellationToken);

    /// <summary>As above, for a given head kernel instance. Equal means the same float bits as scalar on one thread.</summary>
    internal static Timing MeasureHead(IHalfMatrixKernel chosen, HeadInputs inputs, int threads, int warmup, int runs, TimeSpan runLength, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(chosen);
        ArgumentNullException.ThrowIfNull(inputs);
        float[] output = new float[inputs.Shape.Rows];
        var job = new HeadJob(chosen, inputs.Rows, inputs.X, output);
        return Time(chosen.Name, inputs.Shape, job, () => SameBits(output, inputs.Expected), threads, warmup, runs, runLength, cancellationToken);
    }

    // Runs the job once to check it, calibrates the products per run, then times warm-up and measured runs.
    private static Timing Time(string kernel, Shape shape, RowJob job, Func<bool> matchesScalar, int threads, int warmup, int runs, TimeSpan runLength, CancellationToken cancellationToken)
    {
        using var workers = new RowWorkers(threads);
        workers.Run(job, shape.Rows);
        bool matches = matchesScalar();

        // Products per run: grown until one batch takes at least the run length, then 10% more, so measured runs
        // are about the run length even when one product times unevenly (P3 code review C-1).
        int products = 1;
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            long batch = Stopwatch.GetTimestamp();
            for (int i = 0; i < products; i++)
            {
                workers.Run(job, shape.Rows);
            }

            double seconds = Stopwatch.GetElapsedTime(batch).TotalSeconds;
            if (seconds >= runLength.TotalSeconds || products >= MaxProducts)
            {
                products = (int)Math.Min(MaxProducts, Math.Ceiling(products * 1.1));
                break;
            }

            products = (int)Math.Min(MaxProducts, Math.Ceiling(products * Math.Max(2, 1.1 * runLength.TotalSeconds / Math.Max(seconds, 1e-9))));
        }

        var nanoseconds = new List<double>(runs);
        for (int run = 0; run < warmup + runs; run++)
        {
            long start = Stopwatch.GetTimestamp();
            for (int i = 0; i < products; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                workers.Run(job, shape.Rows);
            }

            double elapsed = Stopwatch.GetElapsedTime(start).TotalNanoseconds;
            if (run >= warmup)
            {
                nanoseconds.Add(elapsed / products);
            }
        }

        matches &= matchesScalar();
        return new Timing(kernel, shape, threads, nanoseconds, matches);
    }

    // A cap so a product timed at nearly zero cannot make a run endless.
    private const int MaxProducts = 1_000_000;

    private static IEnumerable<KernelSelector.Candidate> Supported()
    {
        CpuFeatures features = CpuFeatures.Detect();
        return KernelSelector.Candidates.Where(c => c.Supports(features));
    }

    private static IReadOnlyList<IHalfMatrixKernel> SupportedHeads() => KernelSelector.HeadCandidates();

    // Float sums compared by their bits, so a kernel giving -0 for +0 does not pass.
    private static bool SameBits(float[] output, float[] expected) =>
        System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(output).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(expected));

    // Fixed-seed halves below 1 in size with either sign, subnormals included (biased exponent 0 to 14 of 31, every
    // value in that range, so never infinite or NaN; the official embedding's values are of this size), and
    // activations in [-8, 8).
    private static (Half[] Rows, float[] X) HeadData(Shape shape)
    {
        var random = new Random(20261119);
        var rows = new Half[(long)shape.Rows * shape.Inputs];
        Span<ushort> bits = System.Runtime.InteropServices.MemoryMarshal.Cast<Half, ushort>(rows.AsSpan());
        random.NextBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(bits));
        for (int i = 0; i < bits.Length; i++)
        {
            // Clear the top exponent bit (0 to 15), then turn 15 (values from 1 to 2) into 14.
            bits[i] &= 0xBFFF;
            if ((bits[i] & 0x3C00) == 0x3C00)
            {
                bits[i] &= 0xFBFF;
            }
        }

        float[] x = new float[shape.Inputs];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (random.NextSingle() * 16) - 8;
        }

        return (rows, x);
    }

    // Fixed-seed weights with every 2-bit code 0, 1 or 2 (-1, 0, +1), and activations over the full int8 range the
    // quantizer produces.
    private static (byte[] Packed, sbyte[] Activations) Data(Shape shape)
    {
        var random = new Random(20261119);
        byte[] packed = new byte[(long)shape.Rows * (shape.Inputs / 4)];
        for (int i = 0; i < packed.Length; i++)
        {
            packed[i] = (byte)(random.Next(3) | (random.Next(3) << 2) | (random.Next(3) << 4) | (random.Next(3) << 6));
        }

        sbyte[] activations = new sbyte[shape.Inputs];
        for (int i = 0; i < activations.Length; i++)
        {
            activations[i] = (sbyte)random.Next(-127, 128);
        }

        return (packed, activations);
    }

    private sealed class ProductJob(ITernaryKernel kernel, byte[] packed, sbyte[] activations, int[] output, int rowBytes) : RowJob
    {
        protected override void Run(int start, int end) =>
            kernel.MultiplyRows(packed.AsSpan(start * rowBytes, (end - start) * rowBytes), activations, output.AsSpan(start, end - start));
    }

    // As generation's logits job: rows split across threads, each row computed whole by one thread.
    private sealed class HeadJob(IHalfMatrixKernel kernel, Half[] rows, float[] x, float[] output) : RowJob
    {
        protected override void Run(int start, int end) =>
            kernel.MultiplyRows(rows.AsSpan(checked(start * x.Length), checked((end - start) * x.Length)), x, output.AsSpan(start, end - start));
    }
}

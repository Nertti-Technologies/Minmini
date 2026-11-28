# Minmini

A pure .NET library for running BitNet b1.58 (1.58-bit, ternary-weight) language models on ordinary CPUs, with no native toolchain.

*Minmini* (மின்மினி) is Tamil for firefly: small, running on almost no power, and still giving light.

> **Status: in development. The gates for Phases 0 to 3 passed on 27 Nov 2026, and the Phase B (benchmarking) gate for x86 on 28 Nov 2026.** Minmini runs the official model end to end and passes the parity comparisons against the reference implementation and the full-precision weights that define correctness here, with ARM64 NEON and x86 AVX2 kernels equal to the scalar kernel bit for bit. Speed is published for two x86 machines in [Benchmarks](#benchmarks); Apple Silicon figures follow. Phase 4 (developer experience) is implemented but its gate has not passed, and no package is published yet: to try it, build the packages from source ([Trying it before the first package](#trying-it-before-the-first-package)). "Implemented" means the code and its tests exist; "passed" is reserved for a phase whose gate has passed.

## Contents

- [Project status](#project-status)
- [What Minmini is](#what-minmini-is)
- [Benchmarks](#benchmarks)
- [Background: ternary models](#background-ternary-models)
- [Design principles](#design-principles)
- [Architecture](#architecture)
- [How inference works](#how-inference-works)
- [Kernels](#kernels)
- [Model files and downloads](#model-files-and-downloads)
- [Verification](#verification)
- [Security model](#security-model)
- [API](#api)
- [Command-line tool](#command-line-tool)
- [Error codes](#error-codes)
- [Platforms](#platforms)
- [Roadmap](#roadmap)
- [Out of scope](#out-of-scope)
- [Known limits](#known-limits)
- [Building from source](#building-from-source)
- [Contributing](#contributing)
- [Licence](#licence)
- [Acknowledgements](#acknowledgements)

## Project status

| Phase | Delivers | State | Gate |
| --- | --- | --- | --- |
| 0. Foundations | Solution skeleton, four-platform test runs, licence checks, golden test data | Complete | Passed 27 Nov 2026 |
| 1. Spike | GGUF reader, scalar kernel, first token matching the reference | Complete: first token matches the reference on all 10 golden prompts | Passed 27 Nov 2026 |
| 2. Correctness | Tokenizer, KV cache, sampler, generation loop, full parity harness | Complete: comparisons 2 and 3 pass with measured tolerances; tokenizer matches the official one on the test corpus | Passed 27 Nov 2026 |
| 3. Speed | NEON and AVX2 kernels equal to scalar, threading, batched prompt processing | Complete: every SIMD kernel equals the scalar kernel bit for bit on all four platforms | Passed 27 Nov 2026 |
| 4. Developer experience | Model download, `IChatClient` adapter, CLI, prerelease package | Implemented, reviewed and clean-machine tested on Windows, macOS and Linux; the prerelease publish is open | Not passed |
| B. Benchmarking | The benchmark report under the project's method, and tuning taken from it | Complete for x86: report for Linux x64 and Windows x64, attention and the per-token steps vectorised and threaded, defaults confirmed by measurement; Apple Silicon to follow | Passed 28 Nov 2026 (x86) |

A phase is complete only after a code review, a security review, fixes for their findings, and a gate of automated and manual checks, including the parity comparisons in [Verification](#verification). Packages stay prerelease until all five gates have passed.

## What Minmini is

Minmini loads a BitNet b1.58 model from a GGUF file and generates text on the CPU, entirely in managed code. It is a library first: the model stays loaded inside your process and is called through a streaming API or through `Microsoft.Extensions.AI`'s `IChatClient`.

It exists because running these models from .NET today means building and shipping a native C++ toolchain per platform. Minmini's goal is that `dotnet add package` is the whole installation.

It is deliberately narrow. It supports one model architecture and one weight format, so that it can be small, verifiable and maintainable.

What that buys, and what it costs:

- **One package, no native code in your process.** No per-platform binaries to ship, load or debug; the same managed code runs, and is debuggable, wherever .NET runs.
- **Model files are untrusted input.** Every file is validated before anything is allocated, and must match the shipped manifest by length and SHA-256; downloads go only to the model hub over HTTPS and are checked against the same manifest. See [Security model](#security-model).
- **Results you can check.** Kernels equal the scalar specification bit for bit, output does not depend on the thread count, and parity with the reference implementation and with the full-precision weights is tested at every gate.
- **The cost is speed.** On the two x86 machines measured so far, Minmini generates at 60 to 75% of the native reference implementation's speed and takes about 1.6 to 1.7 times as long to read a long prompt ([Benchmarks](#benchmarks)).

## Benchmarks

Measured on 28 Nov 2026 at commit `a072b10` under the project's benchmark method, with the reference implementation run on the same machine in the same session. Speed depends heavily on the CPU and its memory, so each machine has its own table and no single figure stands for all hardware. Apple Silicon results are still to be measured and will be added here.

**Headline, each engine at its own best thread count:**

| Machine | Generation, Minmini / reference | Ratio | First token of a 466-token prompt, Minmini / reference |
| --- | --- | --- | --- |
| Linux x64, Intel Core i5-10400 | 15.33 / 20.37 tok/s (6 threads each) | 0.75 | 5.66 s (12 threads) / 3.33 s (12 threads) |
| Windows x64, Intel Core i7-9750H | 13.52 (12 threads) / 22.65 tok/s (6 threads) | 0.60 | 7.30 s (6 threads) / 4.47 s (12 threads) |

### Method

- **Engines.** Minmini (`minmini bench`, Release build, .NET 10.0.15, `avx2` kernel) against the reference implementation [microsoft/BitNet](https://github.com/microsoft/BitNet) at commit `404980e`, the pinned CPU-only build that produced the golden data, with its I2_S kernel. The reference was driven by a small timing program linked against its own libraries, so both measure the same things the same way.
- **Equal work.** Greedy decoding; both engines run every reply to its full length with the end token ignored (`--ignore-end`), so they generate the same number of tokens. Both process identical prompt tokens: the reference's tokenizer splits this file's text slightly differently, so it was given Minmini's token IDs directly.
- **Workloads.** W1: an 18-token prompt and 128 generated tokens, for generation speed. W2: a 466-token English passage and 16 generated tokens, for time to first token.
- **Runs.** 1 warm-up discarded, then 10 measured runs per engine, workload and thread count; the tables give the median and the spread ((max - min) / median). Threads 1, 6 (one per physical core) and 12 (every logical processor).
- **Definitions.** Generation speed is (tokens - 1) over the time from the first token to the last. Time to first token runs from submitting the prompt to choosing the first reply token. Peak memory is the process working set: Minmini samples its own every 20 ms; the reference was measured by the operating system (Linux, maximum resident set size) or polled every 200 ms (Windows).
- **Conditions.** Mains power, the operating system's performance power mode, nothing else heavy running. On Linux each step waited for an idle machine and was repeated if other programs used more than half a core during it (one step was repeated in the first full run; none in the published one). A set whose spread exceeded 10% was run again once (the same day at `ae2d32b`); sets still above 10% are marked †.

### Linux x64: Intel Core i5-10400

6 cores, 12 threads, 64 GB; Ubuntu 26.04.1 LTS (kernel 7.0), power profile `performance`.

| Threads | Generation (tok/s), Minmini / reference | Ratio | First token, W2 (s), Minmini / reference | Peak memory W1 (MB), Minmini / reference |
| --- | --- | --- | --- | --- |
| 1 | 4.13 (1%) / 10.23 (6%) | 0.40 | 24.96 (6%) / 17.81 (0%) | 1,391 / 1,538 |
| 6 | 15.33 (2%) / 20.37 (5%) | 0.75 | 5.73 (10%) / 3.67 (7%) | 1,532 / 1,538 |
| 12 | 15.00 (13%) † / 15.91 (67%) † | 0.94 | 5.66 (5%) / 3.33 (10%) | 1,581 / 1,538 |

### Windows x64: Intel Core i7-9750H (laptop)

6 cores, 12 threads, 32 GB; Windows 11 Pro (10.0.26300), Ultimate Performance power plan.

| Threads | Generation (tok/s), Minmini / reference | Ratio | First token, W2 (s), Minmini / reference | Peak memory W1 (MB), Minmini / reference |
| --- | --- | --- | --- | --- |
| 1 | 4.14 (4%) / 10.76 (5%) | 0.38 | 26.46 (7%) / 19.55 (3%) | 1,378 / 1,498 |
| 6 | 12.81 (7%) / 22.65 (7%) | 0.57 | 7.30 (14%) † / 5.33 (17%) † | 1,514 / 1,498 |
| 12 | 13.52 (8%) / 22.42 (25%) † | 0.60 | 7.62 (7%) / 4.47 (11%) † | 1,550 / 1,498 |

### Reading the numbers

- **Threads.** On both machines Minmini gains little beyond one thread per physical core. Generation reads every weight once per token (the output head alone is 128,256 x 2,560 half-precision values, 656 MB), so it is limited mostly by memory bandwidth, not arithmetic. The reference at 12 threads varied widely between runs on both machines (spreads of 25 to 67%); its 6-thread figures are its steadiest, which is why the headline compares best against best.
- **One thread.** Single-threaded, Minmini is at 0.38 to 0.40 of the reference: its kernels are portable .NET vector code, while the reference's are written specifically for each instruction set.
- **Long prompts.** Prompt tokens are processed in batches of 16, with attention and the steps between the matrix products split across threads; the reference is still 1.6 to 1.7 times as fast to the first token.
- **Memory.** About 1.3 GB in a fresh process, close to the reference. The 6- and 12-thread figures were measured after the earlier thread counts in the same process and may read up to about 120 MB high. With the 466-token prompt (W2), Minmini peaks at about 2.0 GB at 6 and 12 threads (1.7 GB at one), against the reference's 1.5 to 1.6 GB.
- **Tuning.** Rows per thread chunk (32, 64, 128), prompt batch size (16, 32, 64) and the JIT's aggressive optimisation of the kernels were measured on both machines; no alternative beat the defaults by more than run-to-run variation, so the defaults stand. Workers spin for 50 µs between products before sleeping: on the laptop that is 20% faster than not spinning, and still 6% faster when two 12-thread generations share the CPU; the desktop agreed.

### Reproduce

`minmini bench` prints the same report, without the reference, on your own hardware:

```text
minmini bench -m microsoft/bitnet-b1.58-2B-4T-gguf --ignore-end --max-tokens 128 --threads 1,6,12
minmini bench --kernels
```

The report records the machine, CPU features, kernel, thread count and command line, and never the prompt text or local paths, so it can be shared. Results from other machines are welcome as issues; please include the whole report.

## Background: ternary models

A conventional language model stores each weight as a 16- or 32-bit floating-point number. BitNet b1.58 models are trained so that every weight in their linear layers is one of three values: -1, 0 or +1. Three states carry log2(3) ≈ 1.58 bits of information, which gives the family its name.

Two consequences matter for a runtime:

- **Size.** Weights pack into 2 bits each. The official model has about 2.4 billion parameters; its GGUF file is 1,187,801,280 bytes.
- **Arithmetic.** A matrix-vector product with ternary weights needs no multiplications. Each output is a sum of some activations minus a sum of others; zeros are skipped. With activations quantised to 8-bit integers, the hot loop is integer addition and subtraction, which SIMD instructions do many at a time.

The official model, BitNet b1.58 2B4T, uses 1.58-bit weights with 8-bit activations, rotary position embeddings, squared-ReLU feed-forward activations, sub-layer normalisation, no bias terms, a 128,256-entry vocabulary and a 4,096-token context window.

These speed and memory benefits only appear in a runtime written for the format. Running the same weights through a general floating-point framework gives no gain, which is why a dedicated implementation is needed.

## Design principles

1. **Correct before fast.** A plain scalar implementation is the ground truth. Optimised code is written only after the scalar pipeline matches the reference implementation, and must then equal the scalar results exactly.
2. **No native build.** Managed code only. No C++ compiler, no CMake, no per-platform binaries.
3. **Fail loudly.** A model file with missing metadata or an unexpected tensor format, an option the model cannot honour, or a message it cannot read is rejected with a specific error code. There are no silent fallbacks.
4. **Narrow contracts.** Each part sits behind a small interface so it can be tested on its own.
5. **Zero dependencies in the core.** Only the optional `Minmini.Extensions.AI` adapter references third-party packages.
6. **Honest numbers.** No speed claim appears here without a published benchmark naming hardware, thread count and method: see [Benchmarks](#benchmarks).

## Architecture

Six projects. Each depends only on those it points to.

```mermaid
graph TD
    Cli[Minmini.Cli] --> Core
    Ext[Minmini.Extensions.AI] --> Core
    Core[Minmini.Core] --> Kernels[Minmini.Kernels]
    Core --> Tokenizer[Minmini.Tokenizer]
    Core --> Gguf[Minmini.Gguf]
    Tokenizer --> Gguf
```

| Project | Responsibility | Contract (internal ones are used only between Minmini's own assemblies) | State |
| --- | --- | --- | --- |
| `Minmini.Gguf` | Parses and validates model files; reads tensors with positioned reads | `IModelFile` (internal), `MinminiException` | Implemented |
| `Minmini.Tokenizer` | Byte-pair tokenizer and chat format, built from file metadata | `ModelTokenizer` | Implemented |
| `Minmini.Kernels` | Ternary matrix products (scalar, ARM64 NEON, x86 AVX2) and the half-precision output head | `ITernaryKernel`, `IHalfMatrixKernel` (internal) | Implemented |
| `Minmini.Core` | Forward pass, KV cache, sampler, generation loop, model download and cache | `TernaryModel` | Implemented |
| `Minmini.Extensions.AI` | `IChatClient` adapter and dependency-injection registration | extension methods | Implemented |
| `Minmini.Cli` | `run`, `verify` and `bench` commands | command line | Implemented |

Everything a caller needs, from loading and generation (including `ChatTurn`) to every exception and error-code type, is in the namespace `Minmini`, so one `using Minmini;` covers it. The model's tokenizer, `ModelTokenizer`, is in `Minmini.Tokenizer`. The building blocks inside the projects (file reader, kernels, tokenizer implementation) are internal, so the public API is small and a test pins it. The tokenizer, sampler and kernels are not extension points in version 1: `ModelTokenizer` lets you use the built-in tokenizer, not supply another. Any of them can be opened later without breaking callers.

Engineering rules that apply across the code base:

- **Target frameworks:** `net10.0` and `net11.0`, with the SDK pinned in `global.json`.
- **Nullable reference types** enabled; warnings are errors, including the code-analysis rules for `ConfigureAwait` and cancellation-token forwarding.
- **Async:** generation and loading are CPU-bound. They run on dedicated worker threads, never on a caller's thread-pool thread, and generation is exposed as `IAsyncEnumerable<T>` with a `CancellationToken` checked on every token.
- **Unsafe code:** `unsafe` blocks and hardware intrinsics are confined to `Minmini.Kernels`. This is the project's one deliberate tight coupling, to CPU instruction sets, and each kernel file documents what it depends on and why. Tests enforce the project boundaries, including this one.
- **Errors:** explicit exception types deriving from `MinminiException`, each carrying a stable code with an `MN` prefix. See [Error codes](#error-codes).

## How inference works

Generating one token follows the standard decoder-only transformer path, with ternary linear layers:

1. **Tokenise.** The conversation is rendered through the model's chat format and encoded to token IDs with a byte-pair tokenizer built from the vocabulary stored in the model file. Special-token text inside user content is encoded as plain text, so it cannot act as a control token.
2. **Embed.** Token IDs index the embedding table, which is not a ternary layer.
3. **Transformer blocks.** Each block applies normalisation, self-attention with rotary position embeddings, and a feed-forward network. Every linear layer inside a block is a ternary layer:
   - the input activations are scaled and quantised to 8-bit integers;
   - the ternary kernel computes the exact integer matrix-vector product;
   - the result is rescaled to floating point using the layer's stored weight scale and the activation scale.
4. **KV cache.** Attention keys and values for earlier positions are cached in half precision, as the reference keeps them. Storage grows with the tokens processed rather than being sized for the full context up front, and a position counts only once every block has written it, so a token that fails part way leaves the cache unchanged.
5. **Output.** A final normalisation and a projection through the embedding table produce logits over the vocabulary.
6. **Sample.** The sampler picks the next token: greedy at temperature 0, otherwise top-k, softmax at the temperature, then top-p, with an optional repetition penalty and a seed for reproducibility. Ties always go to the lower token ID, so a seed gives the same tokens on every platform. The repetition penalty looks at text tokens only, so the prompt's control tokens do not make ending a reply less likely.

Prompt tokens are processed in batches of up to 16: each weight row is read once per batch instead of once per token, and every value is computed exactly as it would be for that token alone, so the logits are identical to one-at-a-time processing. Matrix products are split by rows, attention by token and head, and the steps between the products by token, across dedicated worker threads, which spin briefly between jobs before sleeping; the split never changes any value's arithmetic, so the results are the same on any thread count.

The loop repeats until the model produces any control token (which is never returned as text), the token limit, or cancellation. If the context fills during a reply, every token so far is delivered and then MN4002 is raised.

## Kernels

The kernel is the only performance-critical component: it computes `y = W·x` where `W` is ternary and `x` is a vector of 8-bit activations.

- **Format (confirmed at the Phase 1 gate against the reference's golden data).** I2_S stores 2 bits per weight in blocks of 128 weights per 32 bytes, rows back to back, followed by one 32-byte block whose first 4 bytes are the tensor's single float32 scale (the other 28 bytes are undefined). Within a block, byte *k* holds weights *k* (bits 7-6), *k* + 32 (bits 5-4), *k* + 64 (bits 3-2) and *k* + 96 (bits 1-0). Codes 0, 1 and 2 mean -1, 0 and +1; code 3 is never written, so every code is checked once at load and a 3 is refused as corrupt data (MN1010). A weight's value is its ternary digit times the scale, which must be finite, positive and at most the largest half-precision value.
- **Embedding and output head.** The token embedding `token_embd.weight` is F16 (half precision), 128,256 rows of 2,560 values in the official model, and it is not ternary. The output projection is tied to it: logits are the final hidden state times the embedding rows, computed by the head kernel in float with a fixed summation order, so the logits are identical on every CPU and thread count. Attention's scores and value sums run on the same kernel family, over the half-precision cache, with the same guarantee.
- **Scalar kernel.** A straightforward loop with an exact 32-bit integer accumulator, whose worst-case bound is stated in the code and tested at that bound. It is the specification for every other kernel and the permanent fallback.
- **SIMD kernels.** `neon-dot` (ARM64 with the SDOT instruction), `neon` (ARM64 without it) and `avx2` (x86-64), written with `System.Runtime.Intrinsics`, plus batched forms that multiply several prompt tokens against each weight row at once. The output head runs on 128-bit vectors (`vector128`), with `scalar` as its fallback.
- **Exact equality.** The ternary arithmetic is integer, so there is no rounding tolerance: every SIMD kernel returns bit for bit the same result as the scalar kernel, tested at maximum activation values, at the accumulator bound, at lengths that are not a multiple of the vector width and at batch sizes 1 to 16 and beyond. The head kernels are checked by their float bits against the scalar head.
- **Selection.** CPU features are detected once when a model loads, the fastest kernel the CPU supports is chosen, and its name is reported in `ModelInfo.Kernel` (and by the CLI). CPUs with neither NEON nor AVX2 use the scalar kernel.

Lookup-table kernels (TL1, TL2) are not part of version 1.

## Model files and downloads

Minmini reads GGUF files and treats every model file as untrusted input:

- Magic, version, tensor and metadata counts, offsets and sizes are validated against the file length before anything is allocated or read. The header and metadata together have a 64 MiB budget, and metadata strings and arrays have size caps.
- Files are opened read-only, and tensors are read with positioned reads, not a memory mapping. Pipes and devices are refused before opening, so loading cannot hang on them.
- F32 and F16 values must be finite and I2_S scales within range. A tensor in an unexpected format, or missing tokenizer metadata, is an error with a specific code.
- Every file must match an entry in a manifest shipped with Minmini, by length and SHA-256. The file is read once, in a single pass, and the SHA-256 is computed over exactly the bytes that were parsed and loaded, so a file changed during loading cannot pass under another file's entry.

Model weights are **not** distributed with Minmini. A hub model is downloaded on first use into a per-user cache:

| Platform | Default cache |
| --- | --- |
| macOS | `~/Library/Caches/Minmini` |
| Linux | `$XDG_CACHE_HOME/minmini`, else `~/.cache/minmini` |
| Windows | `%LOCALAPPDATA%\Minmini\Cache` |

- The download address is built only from the manifest entry (repository, a pinned revision and the file name), never from caller text.
- Redirects are followed by hand, at most five, and every hop must be HTTPS on the default port to `huggingface.co`, a subdomain of it, or a host under `hf.co`, which is where the hub's content delivery hosts sit. Anything else is refused before connecting (MN5002).
- The bytes go to a temporary file in the cache, never beyond the manifest length, and are hashed as they arrive. A matching file is renamed into place; any mismatch deletes it (MN5004). Error messages name hosts, never full URLs, because delivery URLs carry signed query strings.
- A cached model loads without network access, and its SHA-256 is checked again on every load. A damaged cached copy is deleted and reported, not silently fetched again.
- A local file path never touches the network.

The supported model is the official BitNet b1.58 2B4T GGUF, `microsoft/bitnet-b1.58-2B-4T-gguf`. Other models are added one at a time, each with a manifest entry and parity tests.

## Verification

Correctness is defined by three independent comparisons, which must pass on every supported platform before a release:

1. **SIMD against scalar.** Exact equality of kernel outputs (Phase 3).
2. **Minmini against the reference implementation.** For fixed prompts with greedy decoding, the token sequences must be identical up to any step where the reference itself is at a near-tie, and the logits after the prompt must agree within stated tolerances.
3. **Minmini against the model's bf16 weights.** Logits are compared with an independent implementation run from the published bf16 weights, which catches an error that two ternary implementations might share.

**Golden data.** Ten prompts in several languages, captured from a pinned build of the reference implementation (June 2025; builds from November 2025 on produce wrong output for this model) on an x86 AVX2 machine, and from the published bf16 weights on a GPU. It is kept outside the repository; without it those tests are skipped, and **a skipped parity test does not count as a pass at a gate**.

**Tolerances, measured on that data.** The reference does not agree with itself exactly: its batched and one-token-at-a-time decodes differ in the margin between the top two logits by up to 0.41 at the 99th percentile, and pick different tokens at 6 of 320 greedy steps. So:

| Check | Rule | Measured |
| --- | --- | --- |
| First token | Same as the reference | 10 of 10 prompts |
| Greedy sequence | Identical; a difference is excused only where the reference's own top-two margin is below 0.5 | 7 of 10 identical over 32 tokens; 3 differ, at reference margins 0.21, 0.001 and 0.05 |
| Logits after the prompt | Same top token, cosine at least 0.95, largest difference at most 2.5 | Worst cosine 0.964, worst difference 1.81 |
| Against bf16 | Minmini's correlation with the bf16 logits at most 0.05 below the reference's | Largest gap 0.037; 0.004 or less on 9 of 10 prompts |

Each limit is an estimate set just beyond the measured worst case. Every check is written as the condition that must hold, so a NaN or a missing value fails rather than passes.

At the gates for Phases 0 to 3 and Phase B, the parity comparisons passed on macOS ARM64 (Apple M3 Max), Linux x64 (Intel i5-10400) and Windows x64 (Intel i7-9750H), and the whole test suite passed on those and on Linux ARM64, all on the same commit.

What is tested today, on synthetic models built in the tests:

- The forward pass against an independent double-precision implementation, and the generation loop against the forward pass and sampler run by hand.
- The tokenizer against the official tokenizer's output over a multilingual corpus.
- Malformed files: truncated files, bad offsets, oversized counts, wrong tensor types, and random corruption.
- The download path against a simulated network: redirects, refused hosts, wrong and partial bodies, stalls and cancellation.
- The `IChatClient` adapter and the command-line tool, in process.
- That the catalogue of error codes never changes meaning, and that project dependencies follow the architecture.

Every phase gate requires every test, on both target frameworks, to pass on all four platforms on the gate commit: macOS ARM64, Linux x64, Linux ARM64 and Windows x64. These runs are made on the project's own machines (Linux ARM64 in a container) and recorded per machine. A local gate script also checks that no private file, model file or secret is tracked, that no competitor is named, that the third-party notices are current, and that the packages have their planned shape. The repository also carries a CI workflow for the same checks.

## Security model

- **Untrusted model files:** strict validation, read-only positioned reads and the manifest check, as described above.
- **Downloads:** HTTPS only, hub hosts only, at most five checked redirects, length and SHA-256 verification, and paths confined to the cache folder. On Unix, cache folders Minmini creates are accessible only to the current user.
- **Privacy:** prompts and completions are never logged and never sent anywhere. Minmini has no telemetry. `ChatTurn` and `GeneratedToken` print their length, not their text, so logging one never logs what was said. The command-line benchmark report shows the prompt's length, not its text.
- **Error messages** never contain prompt or completion text. They may contain local file paths (for example in MN1009), which can include a user name; treat them accordingly before logging them or sending them anywhere.
- **Prompt handling:** user text cannot inject control tokens, and control tokens the model generates are never returned as text.
- **Supply chain:** the core has no third-party dependencies. Every dependency's licence is recorded before it is added, and a generated third-party notices file ships with each package.

To report a vulnerability, use GitHub's private vulnerability reporting: the repository's **Security** tab, then **Report a vulnerability**. Please do not open a public issue for a security problem.

## API

Implemented, not yet released; names may still change before the first prerelease.

### Chat through `Microsoft.Extensions.AI`

```csharp
using Microsoft.Extensions.AI;
using Minmini;

await using TernaryModel model = await TernaryModel.LoadAsync(
    ModelSource.FromHub("microsoft/bitnet-b1.58-2B-4T-gguf"),
    new ModelOptions { ContextTokens = 4096 },
    cancellationToken);

IChatClient chat = model.AsChatClient();

await foreach (ChatResponseUpdate update in chat.GetStreamingResponseAsync(
    "Summarise in one sentence: delivery within 30 days of order, FOB destination.",
    new ChatOptions { Temperature = 0f, MaxOutputTokens = 64 },
    cancellationToken))
{
    Console.Write(update.Text);
}
```

The adapter maps `Instructions`, `Temperature`, `TopP`, `TopK`, `Seed` and `MaxOutputTokens`. Any other option that is set (tools, JSON output, stop sequences, frequency or presence penalties, a different model ID, and so on) is refused with MN4001 rather than ignored. Messages must be text with the system, user or assistant role; anything else is MN4004. The final update carries the finish reason (`Stop` or `Length`) and the output token count. The client does not own the model: dispose the model, not the client.

### Dependency injection

```csharp
// Loads (and if needed downloads) the model on the first request; registration never blocks.
services.AddMinmini(ModelSource.FromHub("microsoft/bitnet-b1.58-2B-4T-gguf"));

// Or register a model you have already loaded.
services.AddMinmini(model);
```

The lazily loading client loads once even when several requests arrive together. A caller that cancels stops waiting without stopping the load, and a failed load is tried again by the next request. The container disposes the client, which disposes the model, even if it is still loading.

### Token stream

```csharp
await foreach (GeneratedToken token in model.GenerateAsync(
    [new ChatTurn(ChatTurnRole.System, "Answer in one word."), new ChatTurn(ChatTurnRole.User, "Capital of France?")],
    new GenerationOptions { Sampling = SamplingOptions.Greedy, MaxTokens = 16 },
    cancellationToken))
{
    Console.Write(token.Text);
}
```

| Type | Members |
| --- | --- |
| `TernaryModel` | `LoadAsync(string path, …)`, `LoadAsync(ModelSource source, …)`, `GenerateAsync`, `Info`, `Tokenizer`, `Dispose`, `DisposeAsync` |
| `ModelSource` | `FromFile(path)`, `FromHub(repository)` |
| `ModelOptions` | `ContextTokens` (default: the model's), `CacheDirectory` (default: the per-user cache), `DownloadProgress`, `Threads` (default: one per logical processor; the output does not depend on it) |
| `GenerationOptions` | `Sampling`, `MaxTokens` (default 512) |
| `SamplingOptions` | `Temperature` 0.8, `TopK` 40, `TopP` 0.95, `RepetitionPenalty` 1 (off), `RepetitionWindow` 64, `Seed`; `SamplingOptions.Greedy` |
| `ModelInfo` | `Name`, `Kernel`, `ContextTokens`, `VocabularySize`, `Threads` |
| `GeneratedToken` | `Id`, `Text` |

Several generations can run at once on one model; each holds a worker thread and its own KV cache, so hosts serving many users should limit how many run together. Disposing the model refuses new generations and releases its weights once the generations already running have finished, even if the model object is kept.

## Command-line tool

`minmini` is a .NET tool (package `Minmini.Cli`, not yet published). The reply goes to standard output; status and timings go to standard error, so a reply can be piped on its own.

```text
$ minmini run -m microsoft/bitnet-b1.58-2B-4T-gguf -p "What is the capital of France? Answer in one word." --temperature 0
model     BitNet b1.58 2B4T   format I2_S   context 4096 tokens
verify    sha256 ok   metadata ok
kernel    neon-dot   threads 16
Paris

output    1 token    … s   (first token after … s)
```

```text
$ minmini verify -m ./broken-model.gguf
error MN1007: metadata key 'general.architecture' is missing. The file is not a complete model; download or convert it again.
```

| Command | Does |
| --- | --- |
| `run -m <model> -p <prompt>` | Generates a reply. Options: `--system`, `--max-tokens`, `--temperature`, `--top-k`, `--top-p`, `--seed`, `--context`, `--threads`, `--cache`, `-q`/`--quiet`. |
| `verify -m <model>` | Checks a model completely: structure, metadata, every tensor and the SHA-256. Downloads a hub model first if it is not cached. |
| `bench -m <model>` | Times greedy generation following the project's benchmark method: warm-up runs discarded, then median, min, max and spread of time to first token, prompt speed, generation speed and peak memory, with the machine, CPU features, thread count and command line. Options: `--prompt`, `--max-tokens`, `--runs` (default 10), `--warmup` (default 1), `--threads` (a list such as `1,12,16` gives one report per count; greedy output must match across them), `--ignore-end` (runs every reply to `--max-tokens`, past the end token, so runs and engines can be compared at equal lengths). Prompt speed is prompt tokens over the time to the first reply token. The report names neither the prompt nor local paths, so it can be shared. |
| `bench --kernels` | Times each kernel alone, with no model: ns per matrix-vector product on the official model's four ternary shapes and on the 128,256 x 2,560 output head, for every kernel this CPU runs, at 1 thread and all logical processors (or `--threads`). Synthetic fixed-seed inputs; every setup is checked equal to the scalar kernel on one thread (the head by its float bits), and a mismatch fails the run. Needs about 0.7 GB for the head. |

`-m` takes a file path or a hub repository; an existing file always wins. Exit codes: 0 success, 1 a Minmini error (its code is printed), 64 a wrong command line, 130 cancelled.

## Error codes

Every error a user can cause has a stable code; a code never changes meaning once released. Catch `MinminiException` (namespace `Minmini`) and read `Code`.

| Code | Meaning |
| --- | --- |
| MN1001 | Not a GGUF file: wrong magic bytes, or too short to hold a header |
| MN1002 | Unsupported GGUF version or byte order |
| MN1003 | A count, length or size exceeds its cap or the bytes left in the file |
| MN1004 | A tensor has an unexpected type |
| MN1005 | A tensor is missing, duplicated, unexpected, or has the wrong shape |
| MN1006 | A tensor offset is misaligned, out of bounds, overlapping, or leaves a gap |
| MN1007 | A metadata key is missing, malformed, duplicated, of the wrong type, or out of range |
| MN1008 | The model architecture is not supported |
| MN1009 | The file could not be opened or read; the message includes the operating system's reason and the path |
| MN1010 | Tensor data holds a value its format does not allow, such as an invalid ternary code or scale |
| MN1011 | A valid model file, but not one Minmini supports: its size or SHA-256 matches no manifest entry |
| MN2001 | The tokenizer family is not byte-level BPE |
| MN2002 | The pre-tokenizer is missing, unknown, or disagrees with the manifest |
| MN2003 | The vocabulary or merges cannot form a working tokenizer |
| MN2004 | No known chat format, or the vocabulary lacks its control tokens |
| MN4001 | An option is outside its range, or a chat option the model cannot honour is set |
| MN4002 | The conversation does not fit in the context; tokens generated before it filled have been delivered |
| MN4003 | The model produced a logit that is not a finite number |
| MN4004 | A chat message holds something a text-only model cannot use (image, audio, tool call or result, other role) |
| MN4005 | `bench --ignore-end`: every text token scored the lowest possible value, so only an end token could follow; indicates a damaged file |
| MN5001 | The repository is not in the shipped manifest |
| MN5002 | A download was sent somewhere Minmini will not go, or redirected more than five times |
| MN5003 | The transfer failed: error status, connection failure, or a stall |
| MN5004 | The bytes received, or a cached copy, do not match the manifest; the bad file was deleted |
| MN5005 | The cache folder could not be created, written or resolved, or (Linux, macOS) its `models` folder is a symbolic link or writable by other users |

MN3xxx is reserved for the Phase 3 kernels.

## Platforms

| | Version 1 target | Today |
| --- | --- | --- |
| Frameworks | .NET 10, .NET 11 | Both, tested at every gate |
| Operating systems | Windows, Linux, macOS | Tests green on Windows x64, Linux x64, Linux ARM64 and macOS ARM64 |
| CPU, optimised | ARM64 with NEON; x86-64 with AVX2 | `neon-dot`, `neon` and `avx2` kernels, equal to scalar bit for bit |
| CPU, fallback | Any CPU .NET supports, using the scalar kernel | Scalar kernel on all platforms |
| GPU, NPU | Not supported | Not supported |

## Roadmap

Version 1 is the five phases in [Project status](#project-status). Next:

- Phase 4: the first prerelease package on nuget.org, then the Phase 4 gate.
- Phase B: the Apple Silicon results, and the default thread count on CPUs with efficiency cores.

Candidates for later releases, each subject to its own design decision:

- OpenAI-compatible HTTP server
- Embedding models and `IEmbeddingGenerator`
- TL1 and TL2 lookup-table kernels
- Schema-constrained JSON output
- Additional BitNet-family models
- Native AOT support

## Out of scope

- Training or fine-tuning
- Other model families or quantisation formats
- Model conversion
- GPU or NPU back ends
- A chat user interface

## Known limits

Of Minmini today:

- **Parity is within tolerances, not exact.** Greedy output can differ from the reference where the reference is itself at a near-tie (3 of the 10 golden prompts, see [Verification](#verification)); after such a step the two continuations differ. The near-tie rule excuses whichever token Minmini picks there.
- **Slower than the native reference.** 60 to 75% of its generation speed and 1.6 to 1.7 times its time to first token on the x86 machines measured ([Benchmarks](#benchmarks)). Apple Silicon is not yet measured, and on CPUs with efficiency cores the default thread count (every logical processor) may not be the fastest.
- **Linux ARM64 has no real-model parity run.** Its full test suite passes, including the kernel equality tests; the parity comparisons run on the other three platforms.
- **No package yet.** Build the packages from source ([Trying it before the first package](#trying-it-before-the-first-package)).

Of the model:

Minmini is a runtime; it cannot make a small model smarter. The official 2B model has a 4,096-token context window, is primarily an English model, and can repeat itself or state things that are wrong. It suits narrow tasks such as classification, extraction and short summaries far better than open-ended reasoning. Evaluate it on your own task before relying on it.

## Building from source

```text
git clone https://github.com/Nertti-Technologies/Minmini.git
cd Minmini
dotnet build
dotnet test
```

Requirements: the .NET SDK version pinned in `global.json`, plus the .NET 10 runtime so the `net10.0` tests can run (the .NET 11 SDK carries only the .NET 11 runtime). Nothing else; the tests build their own small synthetic models and never download the real one.

The parity tests need the golden data, which is not in the repository; without it they are skipped.

### Trying it before the first package

Until the first prerelease is on nuget.org, pack the three packages into a local folder and use them from there. Run the install and add commands outside the clone: the repository's own `nuget.config` maps every package to nuget.org, which blocks a local source.

```text
# in the clone
dotnet pack -c Release -o ~/minmini-packages

# anywhere else: the command-line tool
dotnet tool install --global Minmini.Cli --prerelease --add-source ~/minmini-packages
minmini run -m microsoft/bitnet-b1.58-2B-4T-gguf -p "What is the capital of France? Answer in one word." --temperature 0

# or the library, in your own project
dotnet add package Minmini --prerelease --source ~/minmini-packages
```

The first run downloads the official model (1,187,801,280 bytes) into the per-user cache and checks its SHA-256; later runs load it from there without network access. `-m` also takes the path of a copy you already have.

## Contributing

The project is not yet open for code contributions. Issues are welcome: bug reports, questions and benchmark reports from other machines.

When contributions open:

- Commits follow [Conventional Commits](https://www.conventionalcommits.org/).
- Every optimised code path needs a test proving equality with the scalar path.
- Please do not submit code copied or adapted from projects under copyleft licences; it cannot be accepted into an Apache 2.0 code base.

## Licence

Licensed under the [Apache License 2.0](LICENSE). Third-party notices are in [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt), which is generated from the dependencies the shipped projects actually contain.

## Acknowledgements

Minmini is an independent project and is not affiliated with Microsoft. It runs models from the BitNet b1.58 family published by Microsoft Research, and its kernel design follows the approach of the MIT-licensed reference implementation, [microsoft/BitNet](https://github.com/microsoft/BitNet).

# Minmini

A pure .NET library for running BitNet b1.58 (1.58-bit, ternary-weight) language models on ordinary CPUs, with no native toolchain.

*Minmini* (மின்மினி) is Tamil for firefly: small, running on almost no power, and still giving light.

> **Status: design stage.** No usable code or package exists yet. This document describes the design the project is being built to. It is updated at the end of every phase, when that phase's gate has passed. Anything not marked as passed in the table below is a plan, not a feature.

## Contents

- [Project status](#project-status)
- [What Minmini is](#what-minmini-is)
- [Background: ternary models](#background-ternary-models)
- [Design principles](#design-principles)
- [Architecture](#architecture)
- [How inference works](#how-inference-works)
- [Kernels](#kernels)
- [Model files](#model-files)
- [Verification](#verification)
- [Security model](#security-model)
- [Planned API](#planned-api)
- [Planned command-line tool](#planned-command-line-tool)
- [Platforms](#platforms)
- [Roadmap](#roadmap)
- [Out of scope](#out-of-scope)
- [Known limits of the model](#known-limits-of-the-model)
- [Building from source](#building-from-source)
- [Contributing](#contributing)
- [Licence](#licence)
- [Acknowledgements](#acknowledgements)

## Project status

| Phase | Delivers | Gate |
| --- | --- | --- |
| 0. Foundations | Solution skeleton, CI on four platforms, licence checks, golden test data | Not started |
| 1. Spike | GGUF reader, scalar kernel, first token matching the reference | Not started |
| 2. Correctness | Tokenizer, KV cache, sampler, generation loop, full parity harness | Not started |
| 3. Speed | NEON and AVX2 kernels equal to scalar, threading, published benchmarks | Not started |
| 4. Developer experience | Model download, `IChatClient` adapter, CLI, prerelease package | Not started |

A phase is complete only after a code review, a security review, fixes for their findings, and a gate of automated and manual checks. Packages stay prerelease until all five gates have passed.

## What Minmini is

Minmini loads a BitNet b1.58 model from a GGUF file and generates text on the CPU, entirely in managed code. It is a library first: the model stays loaded inside your process and is called through a streaming API or through `Microsoft.Extensions.AI`'s `IChatClient`.

It exists because running these models from .NET today means building and shipping a native C++ toolchain per platform. Minmini's goal is that `dotnet add package` is the whole installation.

It is deliberately narrow. It supports one model architecture and one weight format, so that it can be small, verifiable and maintainable.

## Background: ternary models

A conventional language model stores each weight as a 16- or 32-bit floating-point number. BitNet b1.58 models are trained so that every weight in their linear layers is one of three values: -1, 0 or +1. Three states carry log2(3) ≈ 1.58 bits of information, which gives the family its name.

Two consequences matter for a runtime:

- **Size.** Weights pack into 2 bits each. The official model has about 2.4 billion parameters.
- **Arithmetic.** A matrix-vector product with ternary weights needs no multiplications. Each output is a sum of some activations minus a sum of others; zeros are skipped. With activations quantised to 8-bit integers, the hot loop is integer addition and subtraction, which SIMD instructions do many at a time.

The official model, BitNet b1.58 2B4T, uses 1.58-bit weights with 8-bit activations, rotary position embeddings, squared-ReLU feed-forward activations, sub-layer normalisation, no bias terms, a 128,256-entry vocabulary and a 4,096-token context window.

These speed and memory benefits only appear in a runtime written for the format. Running the same weights through a general floating-point framework gives no gain, which is why a dedicated implementation is needed.

## Design principles

1. **Correct before fast.** A plain scalar implementation is the ground truth. Optimised code is written only after the scalar pipeline matches the reference implementation, and must then equal the scalar results exactly.
2. **No native build.** Managed code only. No C++ compiler, no CMake, no per-platform binaries.
3. **Fail loudly.** A model file with missing metadata or an unexpected tensor format is rejected with a specific error code. There are no silent fallbacks.
4. **Narrow contracts.** Each part sits behind a small interface so it can be tested, replaced or reused on its own.
5. **Zero dependencies in the core.** Only the optional `Microsoft.Extensions.AI` adapter references a third-party package.
6. **Honest numbers.** No speed claim appears here without a published benchmark naming hardware, thread count and method.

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

| Project | Responsibility | Main contract |
| --- | --- | --- |
| `Minmini.Gguf` | Parses and validates model files; maps tensors read-only | `IModelFile` |
| `Minmini.Tokenizer` | Byte-pair tokenizer and chat template, built from file metadata | `ITokenizer` |
| `Minmini.Kernels` | Ternary matrix products: scalar, ARM64 NEON, x86 AVX2 | `ITernaryKernel` |
| `Minmini.Core` | Forward pass, KV cache, sampler, generation loop | `TernaryModel`, `ISampler` |
| `Minmini.Extensions.AI` | `IChatClient` adapter and dependency-injection registration | none of its own |
| `Minmini.Cli` | `run`, `bench` and `verify` commands | command line |

Engineering rules that apply across the code base:

- **Target frameworks:** `net10.0` and `net11.0`, with the SDK pinned in `global.json`.
- **Nullable reference types** enabled; warnings are errors.
- **Async:** generation is CPU-bound. It runs on dedicated worker threads and is exposed as `IAsyncEnumerable<T>` with a `CancellationToken` checked on every token, so a caller's thread-pool threads are never blocked.
- **Unsafe code:** `unsafe` blocks and hardware intrinsics are confined to `Minmini.Kernels`. This is the project's one deliberate tight coupling, to CPU instruction sets, and each kernel file documents what it depends on and why.
- **Errors:** explicit exception types carrying stable codes with an `MN` prefix.

## How inference works

Generating one token follows the standard decoder-only transformer path, with ternary linear layers:

1. **Tokenise.** The prompt is rendered through the model's chat template and encoded to token IDs with a byte-pair tokenizer built from the vocabulary stored in the model file. Special-token text inside user content is encoded as plain text, so it cannot act as a control token.
2. **Embed.** Token IDs index the embedding table, which is not a ternary layer.
3. **Transformer blocks.** Each block applies normalisation, self-attention with rotary position embeddings, and a feed-forward network. Every linear layer inside a block is a ternary layer:
   - the input activations are scaled and quantised to 8-bit integers;
   - the ternary kernel computes the integer matrix-vector product;
   - the result is rescaled to floating point using the layer's stored weight scale and the activation scale.
4. **KV cache.** Attention keys and values for earlier positions are cached, so each new token costs one pass over one position.
5. **Output.** A final normalisation and projection produce logits over the vocabulary.
6. **Sample.** The sampler picks the next token: greedy, or temperature with top-k, top-p and repetition penalty, with a seed for reproducibility.

The loop repeats until an end-of-sequence token, the token limit, or cancellation.

## Kernels

The kernel is the only performance-critical component: it computes `y = W·x` where `W` is ternary and `x` is a vector of 8-bit activations.

- **Format.** The first supported weight format is I2_S, which packs each ternary weight into 2 bits alongside a per-tensor scale. The exact bit layout is confirmed against the reference implementation in Phase 1 and will be documented here once verified.
- **Scalar kernel.** A straightforward loop. It is the specification for every other kernel and the permanent fallback.
- **SIMD kernels.** ARM64 NEON first, then x86 AVX2, written with `System.Runtime.Intrinsics`. They unpack weights and accumulate many products per instruction.
- **Exact equality.** The arithmetic is integer, so there is no rounding tolerance: a SIMD kernel must return bit-for-bit the same result as the scalar kernel for all inputs, including maximum activation values and lengths that are not a multiple of the vector width.
- **Overflow.** Accumulator widths are justified with a worst-case bound in the code and tested at that bound.
- **Selection.** CPU features are detected once when a model loads. The chosen kernel is reported to the caller; CPUs with neither NEON nor AVX2 use the scalar kernel.

Lookup-table kernels (TL1, TL2) are not part of version 1.

## Model files

Minmini reads GGUF files. A model file is treated as untrusted input:

- Magic, version, tensor and metadata counts, offsets and sizes are validated against the file length before anything is allocated or mapped.
- Metadata strings and arrays have size limits.
- Tensor data is memory-mapped read-only.
- A tensor in an unexpected format, or missing tokenizer or template metadata, is an error with a specific code.

Model weights are **not** distributed with Minmini. They are downloaded on first use, over HTTPS from an allow-listed host, into a per-user cache, and checked against a SHA-256 manifest shipped in the package. A checksum mismatch deletes the file and fails. Supplying a local file path always works without network access.

Version 1 supports the official BitNet b1.58 2B4T model. Other models are added one at a time, each with a manifest entry and parity tests.

## Verification

No release is published unless three independent comparisons pass on every supported platform:

1. **SIMD against scalar.** Exact equality of kernel outputs.
2. **Minmini against the reference implementation.** For fixed prompts with greedy decoding, the token sequences must be identical, and logits must agree within a stated tolerance.
3. **Minmini against the full-precision master weights.** Logits are compared with the model's full-precision reference, which catches an error that two ternary implementations might share.

The tokenizer is checked separately against the model's official tokenizer over a multilingual text corpus. Malformed-file tests cover truncated files, bad offsets, oversized counts and wrong tensor types.

Continuous integration runs every test on both target frameworks on Windows x64, Linux x64 and Linux ARM64 for every push. macOS ARM64 joins in runs started by hand, and every phase gate requires one run that is green on all four platforms.

## Security model

- **Untrusted model files:** strict validation and read-only mapping, as described above.
- **Downloads:** HTTPS only, allow-listed host, checksum verification, redirects to other hosts refused, paths confined to the cache directory.
- **Privacy:** prompts and completions are never logged and never sent anywhere. Minmini has no telemetry. Diagnostic logs contain the model name, kernel, token counts and timings only.
- **Prompt handling:** user text cannot inject control tokens.
- **Supply chain:** the core has no third-party dependencies. Every dependency's licence is recorded, and a third-party notices file ships in each package.

To report a vulnerability, please open a private security advisory on this repository instead of a public issue.

## Planned API

Proposed shape; names may change before Phase 4.

```csharp
using Microsoft.Extensions.AI;
using Minmini;

await using TernaryModel model = await TernaryModel.LoadAsync(
    ModelSource.FromHub("microsoft/bitnet-b1.58-2B-4T-gguf"),
    new ModelOptions { ContextTokens = 4096, Threads = 8 },
    cancellationToken);

IChatClient chat = model.AsChatClient();

await foreach (ChatResponseUpdate update in chat.GetStreamingResponseAsync(
    "Summarise in one sentence: delivery within 30 days of order, FOB destination.",
    cancellationToken: cancellationToken))
{
    Console.Write(update.Text);
}
```

Registration with dependency injection and a lower-level token-streaming API on `TernaryModel` are also planned.

## Planned command-line tool

Proposed output. The timings shown are illustrative, not measurements.

```text
$ minmini run -m microsoft/bitnet-b1.58-2B-4T-gguf -p "Summarise in one sentence: ..."

model     bitnet-b1.58-2B-4T   format I2_S
verify    sha256 ok   metadata ok
kernel    neon-i2s   threads 8   fallback scalar

The supplier must deliver to the buyer's location within 30 days of
receiving the order.

output    19 tokens    0.80 s   (23.8 tok/s)
```

```text
$ minmini verify -m ./broken-model.gguf

error MN1004: tensor 'blk.3.attn_q.weight' declares type F16, expected I2_S.
              No fallback was attempted.
```

- `run` generates text from a prompt.
- `bench` measures tokens per second and reports hardware, kernel and thread count.
- `verify` validates a model file and its checksum without running it.

## Platforms

| | Planned for version 1 |
| --- | --- |
| Frameworks | .NET 10, .NET 11 |
| Operating systems | Windows, Linux, macOS |
| CPU, optimised | ARM64 with NEON; x86-64 with AVX2 |
| CPU, fallback | Any CPU .NET supports, using the scalar kernel |
| GPU, NPU | Not supported |

## Roadmap

Version 1 is the five phases in [Project status](#project-status). Candidates for later releases, each subject to its own design decision:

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

## Known limits of the model

Minmini is a runtime; it cannot make a small model smarter. The official 2B model has a 4,096-token context window, is primarily an English model, and can repeat itself or state things that are wrong. It suits narrow tasks such as classification, extraction and short summaries far better than open-ended reasoning. Evaluate it on your own task before relying on it.

## Building from source

There is nothing to build yet. From Phase 0 onward:

```text
git clone https://github.com/Nerttiyana-Technologies/Minmini.git
cd Minmini
dotnet build
dotnet test
```

Requirements: the .NET SDK version pinned in `global.json`, plus the .NET 10 runtime so the `net10.0` tests can run (the .NET 11 SDK carries only the .NET 11 runtime). Nothing else.

## Contributing

The project is not yet open for code contributions because the foundations are still being laid. Issues and discussion are welcome.

When contributions open:

- Commits follow [Conventional Commits](https://www.conventionalcommits.org/).
- Every optimised code path needs a test proving equality with the scalar path.
- Please do not submit code copied or adapted from projects under copyleft licences; it cannot be accepted into an Apache 2.0 code base.

## Licence

Licensed under the [Apache License 2.0](LICENSE).

## Acknowledgements

Minmini is an independent project and is not affiliated with Microsoft. It runs models from the BitNet b1.58 family published by Microsoft Research, and its kernel design follows the approach of the MIT-licensed reference implementation, [microsoft/BitNet](https://github.com/microsoft/BitNet). Third-party notices ship with each release.

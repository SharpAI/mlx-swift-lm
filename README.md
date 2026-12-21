# MLX Swift LM

MLX Swift LM is a Swift package to build tools and applications with large language models (LLMs) and vision language models (VLMs) in [MLX Swift](https://github.com/ml-explore/mlx-swift).

> [!IMPORTANT]
> **This is the SharpAI fork of [ml-explore/mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm).**
> It tracks upstream (nothing in upstream `main` is missing here) and adds **127 new model types**
> (57 LLM, 71 VLM, one in both) on top of upstream's 110, plus DeepSeek-V4 support, an offline mode and a
> conformance test suite. The table below shows exactly where each model stands.
> Counts are for the commit this README ships with; [How to recount](#how-to-recount) reproduces them.

## How this fork differs from upstream

| | Upstream `ml-explore/mlx-swift-lm` | This fork: usable through the factory today | This fork: implemented in the repo (added on top) |
| --- | ---: | ---: | ---: |
| **LLM** (`LLMTypeRegistry`) | 71 | **117** (+46) | **+57** new types |
| **VLM** (`VLMTypeRegistry`) | 27 | **43** (+16) | **+71** new types |
| **Embedder** (`EmbedderTypeRegistry`) | 12 | **13** (+1) | — |

**The 127 new implementations are the main difference.** They live in `Libraries/MLXLLM/SharpAI/` (56) and
`Libraries/MLXVLM/SharpAI/` (71): model classes, configuration, weight sanitizing and creators, each with
unit tests. 41 of the LLM ones are wired into `LLMModelFactory` and load through the real factory path; the
remaining LLM ones and the other VLM ones follow (VLM needs processors first). If upstream registers the same
`model_type`, upstream wins. They are tested air-gapped: each wired model loads a deterministic synthetic
checkpoint (config.json plus safetensors, generated locally, nothing downloaded) and runs a forward pass.
Reports from real use are welcome.

The 46 extra LLM types usable today are the 41 wired ones plus `deepseek_v3_2`, `gemma4_assistant`,
`glm_moe_dsa`, `jamba_3b` and `deepseek_v4` (DeepSeek-V4, registered through a fork hook that wins over
upstream). The fork also adds 2 and changes 40 existing upstream LLM model files.
The 16 extra VLM types usable today are `cosmos3_omni`, `eagle_2_5_vl`, `intern_s2_preview`, `interns1_pro`,
`interns2_mobius`, `isaac`, `kimi_k3`, `moondream3`, `NemotronH_Nano_Omni_Reasoning_V3`, `nemotron_parse`,
`opencua`, `openpangu_vl`, `phi4-siglip`, `qianfan_ocr`, `qwen3_omni_moe` and `step1`. **Nine of them are
text-only for now** (`interns1_pro`, `interns2_mobius`, `isaac`, `kimi_k3`, `NemotronH_Nano_Omni_Reasoning_V3`,
`opencua`, `openpangu_vl`, `qwen3_omni_moe`, `step1`): image, video and audio input is rejected with a clear
error. The other seven (`cosmos3_omni`, `eagle_2_5_vl`, `intern_s2_preview`, `moondream3`, `nemotron_parse`,
`phi4-siglip`, `qianfan_ocr`) have a real processor. `qwen4_exp` is served by upstream's `MLXLLM`
`Qwen4ExpModel` (text only); the fork's `MLXVLM` copy stays in the tree but is not wired. The 1 extra embedder type is `modernbert`.

Other differences from upstream:

- **DeepSeek-V4** model, KV cache (compressor state) and prompt-cache restore.
- **Offline mode**: `SWIFTLM_OFFLINE` hard-blocks downloads; `HF_HUB_OFFLINE` serves cache hits and
  throws on a miss without waiting (`Libraries/MLXLMCommon/SharpAIOverlay/OfflineGuard.swift`).
- **Conformance suite** under `scripts/conformance/` and `tools/conformance/`: generated expectations
  for every registry, golden-output tests against reference outputs (vLLM-derived), and a sealed offline CI job.
- Extra CI jobs (macOS 15 build and test, sealed offline conformance, umbrella-repo integration).

Everything else is upstream code; we merge upstream regularly, so upstream fixes arrive here.

### How to recount

```bash
git fetch upstream
git show upstream/main:Libraries/MLXLLM/LLMModelFactory.swift   # LLMTypeRegistry keys
python3 scripts/conformance/gen_expectations.py                 # prints registry key counts for this tree
```

`Tests/MLXLMTests/Conformance/ConformanceExpectations.swift` is generated from the same sources and fails
CI when a registry changes without the expectation being regenerated.

> [!IMPORTANT]
> The `main` branch is a _new_ major version number: 3.x.  In order
> to decouple from tokenizer and downloader packages some breaking
> changes were introduced. See [upgrading documentation](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/upgrade) for detailed instructions on upgrading.

> [!IMPORTANT]
> We use `swift-format` to keep the code formatting consistent.  CI has this pinned to `603.0.0` right now. 

[View Current Release Planning](https://github.com/ml-explore/mlx-swift-lm/issues?q=is%3Aissue+is%3Aopen+label%3Arelease-planning) and read about [Contributing](#contributing).

Some key features include:

- Model loading with integrations for a variety of tokenizer and model downloading packages.
- Low-rank (LoRA) and full model fine-tuning with support for quantized models.
- Many model architectures for both LLMs and VLMs.

For some example applications and tools that use MLX Swift LM, check out [MLX Swift Examples](https://github.com/ml-explore/mlx-swift-examples).

## Documentation

Developers can use these examples in their own programs -- just import the swift package!

- [Porting and implementing models](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/porting)
- [Techniques for developing in mlx-swift-lm](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/developing)
- [MLXLLMCommon](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon): Common API for LLM and VLM
- [MLXLLM](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxllm): Large language model example implementations
- [MLXVLM](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxvlm): Vision language model example implementations
- [MLXEmbedders](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxembedders): Popular encoders and embedding models example implementations
- [MLXRerankers](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxrerankers): Score and sort documents by relevance to a query with local reranker models (BGE, Qwen3, Zerank-2, ContextualAI, Jina)
- [MLXDecisions](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxdecisions): Decision models that answer typed questions with probabilities (LiquidAI d1, Fastino GLiDE and GLiNER2.5, and OmniJev OneJev)
- [MLXGuidedGeneration](Libraries/MLXGuidedGeneration/README.md): Grammar-constrained generation (JSON Schema or EBNF) for any MLX model.
- [MLXFoundationModels](Libraries/MLXFoundationModels/README.md): Bridge MLX models into Apple's `FoundationModels.LanguageModel` for use with `LanguageModelSession`. (Requires the macOS/iOS/visionOS 27.0 SDK.)
- [MLXScriptedLM](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxscriptedlm): Scripted tokenizers and language models -- good for tests or stubbing out behavior without weights


## Usage

This package integrates with a variety of tokenizer and downloader packages through protocol conformance. Users can pick from three ways to integrate with these packages, which offer different tradeoffs between freedom and convenience.

See documentation on [how to integrate mlx-swift-lm and downloaders/tokenizers](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/using).

> [!NOTE]
> If the documentation link shows a 404, view the
> [source](https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLMCommon/Documentation.docc/using.md).

## Installation

Add the core package to your `Package.swift`:

```swift
.package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.32.3")),
```

JACCL, the MLX distributed backend for RDMA over Thunderbolt 5, is disabled by default. To enable it, select the `JACCL` trait and retain the default traits:

```swift
.package(
    url: "https://github.com/ml-explore/mlx-swift-lm",
    .upToNextMinor(from: "3.32.3"),
    traits: [.defaults, "JACCL"]
),
```

SwiftPM enables JACCL if any dependency in the package graph requests it.

Then chose an [integration package for downloaders and tokenizers](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/using#Integration-Packages).

> [!NOTE]
> If the documentation link shows a 404, view the
> [source](https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLMCommon/Documentation.docc/using.md).


## Quick Start

See also [MLXLMCommon](Libraries/MLXLMCommon). The simplest way to get started is using the `MLXHuggingFace` macros, which provide a default Hugging Face downloader and tokenizer integration.

## Package.swift

```swift
dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.32.3")),
    .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
    .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
],
targets: [
    .target(
        name: "YourTargetName",
        dependencies: [
            .product(name: "MLXLLM", package: "mlx-swift-lm"),
            .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
            .product(name: "HuggingFace", package: "swift-huggingface"),
            .product(name: "Tokenizers", package: "swift-transformers"),
        ]),
]
```

## Usage

```swift
import MLXLLM
import MLXLMCommon
import MLXHuggingFace
import HuggingFace
import Tokenizers

let model = try await #huggingFaceLoadModelContainer(
    configuration: LLMRegistry.gemma3_1B_qat_4bit
)

let session = ChatSession(model)
print(try await session.respond(to: "What are two things to see in San Francisco?"))
print(try await session.respond(to: "How about a great place to eat?"))
```

For alternative integration approaches (custom downloaders, alternative tokenizer packages, local-only weights), see the [using documentation](Libraries/MLXLMCommon/Documentation.docc/using.md).

## `FoundationModels` integration

`MLXFoundationModels` is a bridge between MLX models and Apple's `FoundationModels` framework: build an `MLXLanguageModel`, pass it to `LanguageModelSession`, and generate through the standard `FoundationModels` API. Requires the macOS/iOS/visionOS 27.0 SDK.

```swift
import Foundation
import FoundationModels
import HuggingFace
import MLXFoundationModels
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

@available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
@Generable
struct Recommendation {
    let attraction: String
    let neighborhood: String
    let tip: String
}

if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
    let model = #huggingFaceLanguageModel(
        configuration: LLMRegistry.gemma3_1B_qat_4bit,
        capabilities: [.guidedGeneration])
    let session = LanguageModelSession(model: model)

    let recommendation = try await session.respond(
        to: "Recommend one thing to do in Chicago.",
        generating: Recommendation.self)
    print(recommendation.content)
    // Recommendation(
    //     attraction: "Art Institute of Chicago",
    //     neighborhood: "Loop",
    //     tip: "Admire Seurat's Sunday on La Grande Jatte up close.")
}
```

## Performance

Benchmarks run on a **MacBook Pro M5 Pro, 64 GB unified memory** using the built-in automated profiler (`run_benchmark.sh → Test 1`).

### DeepSeek-V4-Flash (126 GB, Q3-mixed-gs128-affine)

Model: [`Thump604/DeepSeek-V4-Flash-MLX-Q3-mixed-gs128-affine`](https://huggingface.co/Thump604/DeepSeek-V4-Flash-MLX-Q3-mixed-gs128-affine)

> Dense/Vanilla and TurboQuant (non-SSD) configurations are skipped automatically — the 126 GB model exceeds available physical RAM and would cause system instability.

| Configuration | Context | TTFT | Speed | GPU Alloc (virtual) | GPU InUse peak (physical) |
|---|---|---|---|---|---|
| SSD Stream | 512 | 6.80 s | 4.65 tok/s | 28.4 GB | 16.7 GB |
| SSD Stream | 40,000 | 565 s | 0.32 tok/s | 60.5 GB | 12.5 GB |
| **SSD + TurboQuant** | **512** | **6.35 s** | **4.78 tok/s** | **29.5 GB** | **16.8 GB** |
| **SSD + TurboQuant** | **40,000** | **364 s** | **4.16 tok/s** | **40.6 GB** | **16.8 GB** |
| SSD + 16-Worker Prefetch | 512 | 5.84 s | 4.43 tok/s | 29.3 GB | 16.6 GB |
| SSD + 16-Worker Prefetch | 40,000 | 566 s | 0.32 tok/s | 60.9 GB | 13.6 GB |

**Key findings:**
- **SSD + TurboQuant is the clear winner** — 4.2 tok/s at 40K context vs 0.32 tok/s for baseline SSD Stream (13× faster), and 36% lower GPU virtual allocation (40.6 GB vs 60.5 GB).
- **GPU InUse (physical RAM)** is the peak physical RAM high-water mark, sampled every 0.5 s during prefill + generation. GPU Alloc is the total virtual GPU address space including SSD-backed pages — the true memory demand.
- At 512-token context all three SSD configurations perform similarly (~4.4–4.8 tok/s). TurboQuant's advantage emerges strongly at long context where KV cache compression matters most.

### Running the Benchmark Yourself

```bash
# Build the release binary first
swift build -c release

# Launch the interactive benchmark suite
./run_benchmark.sh
# → Select: 1) Test 1: Automated Context & Memory Profile
# → Select: 11) Thump604/DeepSeek-V4-Flash-MLX-Q3-mixed-gs128-affine
# → Context lengths: 512,40000
```

Results are saved to `docs/profiling/profiling_results_<hostname>.md`.

Here, we combine `MLXFoundationModels` with [`MLXGuidedGeneration`](Libraries/MLXGuidedGeneration/README.md) by requesting a `@Generable` type: the response is grammar-constrained to that type's schema. `MLXGuidedGeneration` is a standalone primitive that constrains any MLX model's output to a schema.

Other capabilities include `.vision`, `.toolCalling`, and `.reasoning`. See [Libraries/MLXFoundationModels](Libraries/MLXFoundationModels/README.md) for the full capability set, custom weights and loaders, and more information about using MLXFoundationModels.

## Reranking

`MLXRerankers` loads local reranker models through one API. `RerankerModelFactory` reads the checkpoint configuration and picks the matching implementation, so BGE v2, Qwen3, Zerank-2, ContextualAI, and Jina v3/v3.5 rerankers share the same calling code. Add the `MLXRerankers` product to your target:

```swift
import HuggingFace
import MLXHuggingFace
import MLXLMCommon
import MLXRerankers
import Tokenizers

let reranker = try await RerankerModelFactory.shared.loadContainer(
    from: #hubDownloader(),
    using: #huggingFaceTokenizerLoader(),
    id: "Qwen/Qwen3-Reranker-0.6B"
)

let candidates = [
    "Swift tasks run inside a hierarchy that propagates cancellation.",
    "The Golden Gate Bridge opened in 1937.",
]
let response = try await reranker.rerank(
    query: "How does Swift structured concurrency work?",
    documents: candidates,
    topK: 1
)
for result in response.results {
    print(result.score, candidates[result.index])
}
```

Scores are model-specific, so do not reuse thresholds across models. See the [MLXRerankers documentation](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxrerankers) for custom checkpoints, document identifiers, and execution limits.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test, and submit changes.

Smaller, focused PRs are easier and quicker to review. Sometimes larger PRs can't be helped. If you want to discuss, feel free to open an issue or ask questions in a PR. If responses are slow, feel free to @ `davidkoski` - there is a lot of activity and it probably just got past me. I will do my best to respond!

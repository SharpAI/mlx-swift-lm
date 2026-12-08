// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

// MARK: - Concurrent weight loading

// MLX's safetensors loader is lazy: `loadArraysAndMetadata` reads only the header, and a
// tensor's bytes are read when its array is evaluated. A single `eval` of everything
// serializes that I/O and the copies into unified memory no matter how fast the disk is.
// Splitting each file into contiguous byte-balanced ranges and evaluating the ranges from
// concurrent `eval` calls overlaps read, copy, and allocation. Measured on an M4 Pro
// (14 cores, 5 GB shards, NVMe at ~6.1 GB/s sequential): the serial loader moves ~3-4.5 GB/s
// while the concurrent one reaches the disk ceiling cold (~5.9 GB/s) and >10 GB/s from the
// page cache -- a 30-45% faster cold load, about 2x warm. `F_RDADVISE`/read-ahead variants
// measured *slower* than the serial baseline because the advised I/O competes with the
// loader's own reads.

/// One tensor's byte range in a safetensors file, from the file's own header.
struct SafetensorSpan: Sendable {
    let name: String
    let byteCount: Int64
    let byteOffset: Int64
}

/// The tensors of the safetensors file at `url`, ordered by their position in the file.
///
/// Reads the 8-byte header length and the JSON header only. Throws when the file is not a
/// well-formed safetensors file; callers fall back to loading the file whole.
func safetensorSpansInFileOrder(url: URL) throws -> [SafetensorSpan] {
    struct Malformed: Error {}

    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }

    guard let lengthData = try handle.read(upToCount: 8), lengthData.count == 8 else {
        throw Malformed()
    }
    let headerLength = lengthData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        .littleEndian
    // a header bigger than this is not a header
    guard headerLength > 0, headerLength <= 512 * 1024 * 1024 else { throw Malformed() }
    guard let headerData = try handle.read(upToCount: Int(headerLength)),
        headerData.count == headerLength,
        let header = try JSONSerialization.jsonObject(with: headerData) as? [String: Any]
    else {
        throw Malformed()
    }

    var spans = [(name: String, begin: Int64, byteCount: Int64)]()
    for (name, value) in header {
        guard name != "__metadata__" else { continue }
        guard let entry = value as? [String: Any],
            let offsets = entry["data_offsets"] as? [Any], offsets.count == 2,
            let begin = (offsets[0] as? NSNumber)?.int64Value,
            let end = (offsets[1] as? NSNumber)?.int64Value,
            begin >= 0, end >= begin,
            end <= Int64.max - Int64(headerLength) - 8
        else {
            throw Malformed()
        }
        spans.append((name, begin, end - begin))
    }
    spans.sort { $0.begin < $1.begin }
    return spans.map {
        SafetensorSpan(
            name: $0.name, byteCount: $0.byteCount,
            byteOffset: Int64(headerLength) + 8 + $0.begin)
    }
}

/// Contiguous index ranges of `byteCounts` whose byte totals are balanced around
/// `total / groupCount`, preserving order.
func contiguousLoadGroups(byteCounts: [Int64], groupCount: Int) -> [Range<Int>] {
    guard !byteCounts.isEmpty else { return [] }
    let total = byteCounts.reduce(0, +)
    guard groupCount > 1, total > 0 else { return [0 ..< byteCounts.count] }

    let groups = Int64(groupCount)
    var ranges = [Range<Int>]()
    var start = 0
    var cumulative: Int64 = 0
    var boundary: Int64 = 1
    for (index, byteCount) in byteCounts.enumerated() {
        cumulative += byteCount
        if boundary < groups, cumulative >= total * boundary / groups {
            ranges.append(start ..< index + 1)
            start = index + 1
            boundary += 1
        }
    }
    if start < byteCounts.count {
        ranges.append(start ..< byteCounts.count)
    }
    return ranges
}

/// How many concurrent evaluations to spread a model's weight loading across.
///
/// Throughput rises with concurrent readers until the disk (cold) or the memory system (warm)
/// saturates -- around 8-16 in-flight readers on Apple silicon. More workers than cores only
/// adds contention.
func weightLoadConcurrency(processorCount: Int = ProcessInfo.processInfo.activeProcessorCount)
    -> Int
{
    max(4, min(16, processorCount))
}

/// Below this size a file is loaded whole: splitting cannot beat a single sequential read.
private let minimumBytesPerLoadGroup: Int64 = 256 * 1024 * 1024

/// Lock-guarded shared state for the concurrent load.
private final class ConcurrentLoadState: @unchecked Sendable {
    private let lock = NSLock()
    private var perFile: [[String: MLXArray]]
    private var perFileMetadata: [[String: String]]
    private var firstError: Error?

    init(fileCount: Int) {
        perFile = Array(repeating: [:], count: fileCount)
        perFileMetadata = Array(repeating: [:], count: fileCount)
    }

    func merge(file: Int, weights: [String: MLXArray], metadata: [String: String]) {
        lock.lock()
        defer { lock.unlock() }
        perFile[file].merge(weights) { _, new in new }
        perFileMetadata[file] = metadata
    }

    func record(error: Error) {
        lock.lock()
        defer { lock.unlock() }
        if firstError == nil { firstError = error }
    }

    /// Preserve file order and tensor metadata, including later-file-wins duplicates.
    func result() throws -> ModelCheckpoint {
        lock.lock()
        defer { lock.unlock() }
        if let firstError { throw firstError }
        var weights = [String: MLXArray]()
        var weightMetadata = [String: [String: String]]()
        for (index, fileWeights) in perFile.enumerated() {
            weights.merge(fileWeights) { _, new in new }
            for name in fileWeights.keys {
                weightMetadata[name] = perFileMetadata[index]
            }
        }
        let metadata = perFileMetadata.first { !$0.isEmpty } ?? [:]
        return ModelCheckpoint(weights: weights, metadata: metadata, weightMetadata: weightMetadata)
    }
}

/// Load and materialize the weights of every file in `urls`, evaluating contiguous byte
/// ranges of each file concurrently.
///
/// Each work item lazily opens its file, evaluates only its assigned tensors (forcing that
/// range's I/O inside the work item), and the results are merged in file order. A file whose
/// header cannot be parsed is loaded whole by one work item, which is exactly the serial
/// loader's behavior for that file.
func loadWeightArrays(urls: [URL]) throws -> (
    weights: [String: MLXArray], metadata: [String: String]
) {
    let checkpoint = try loadModelCheckpoint(urls: urls)
    return (checkpoint.weights, checkpoint.metadata)
}

/// Tensors under `excludedNamespaces` are never read. A file that holds only excluded tensors
/// still supplies its metadata.
func loadModelCheckpoint(
    urls: [URL], excludedNamespaces: [String] = [],
    leavesUnread: @escaping @Sendable (MLXArray) -> Bool = { _ in false }
) throws
    -> ModelCheckpoint
{
    let exclusions = CheckpointNameMapping(excludedNamespaces.map { .excludePrefix($0) })
    return try loadModelCheckpoint(urls: urls, leavesUnread: leavesUnread) {
        exclusions.mapName($0) != nil
    }
}

/// Only tensors whose names pass `isRead` are read. Tensors that pass `leavesUnread` are
/// returned unevaluated, so they are read only if they are used.
func loadModelCheckpoint(
    urls: [URL], leavesUnread: @escaping @Sendable (MLXArray) -> Bool = { _ in false },
    isRead: @escaping @Sendable (String) -> Bool
) throws
    -> ModelCheckpoint
{
    struct WorkItem {
        let file: Int
        let url: URL
        /// tensors this item evaluates; nil evaluates every tensor in the file that is read
        let names: [String]?
    }

    let items: [WorkItem] = {
        var spansPerFile = [[SafetensorSpan]?]()
        var totalBytes: Int64 = 0
        for url in urls {
            let spans = (try? safetensorSpansInFileOrder(url: url))?.filter { isRead($0.name) }
            spansPerFile.append(spans)
            totalBytes += spans?.reduce(0) { $0 + $1.byteCount } ?? 0
        }

        let concurrency = weightLoadConcurrency()
        let groupBytes = max(minimumBytesPerLoadGroup, totalBytes / Int64(concurrency))
        var items = [WorkItem]()
        for (file, url) in urls.enumerated() {
            if let spans = spansPerFile[file], !spans.isEmpty {
                let bytes = spans.reduce(0) { $0 + $1.byteCount }
                let groupCount = max(1, Int(bytes / groupBytes))
                for range in contiguousLoadGroups(
                    byteCounts: spans.map(\.byteCount), groupCount: groupCount)
                {
                    items.append(
                        WorkItem(file: file, url: url, names: spans[range].map(\.name)))
                }
            } else {
                // An empty list reads only the metadata of a file with nothing to read.
                let names: [String]? = spansPerFile[file] == nil ? nil : []
                items.append(WorkItem(file: file, url: url, names: names))
            }
        }
        return items
    }()

    let state = ConcurrentLoadState(fileCount: urls.count)
    let progress = ModelLoadProgressScope.reporter
    let cancellation = ModelLoadCancellation.current
    DispatchQueue.concurrentPerform(iterations: items.count) { index in
        let item = items[index]
        do {
            try cancellation?.check()
            // A caller's withError does not reach this worker thread.
            try withLoaderThreadError {
                // Explicitly the CPU stream: `Load` has no GPU implementation and the arrays
                // land in unified memory either way. The concurrency comes from evaluating
                // disjoint groups from many threads, not from the stream itself.
                let all: [String: MLXArray]
                let metadata: [String: String]
                if let progress {
                    let worker = UUID()
                    (all, metadata) = try loadArraysAndMetadata(url: item.url, stream: .cpu) {
                        progress.update($0, worker: worker)
                    }
                } else {
                    (all, metadata) = try loadArraysAndMetadata(url: item.url, stream: .cpu)
                }

                var selected = [String: MLXArray]()
                if let names = item.names {
                    for name in names {
                        if let array = all[name] { selected[name] = array }
                    }
                } else {
                    selected = all.filter { isRead($0.key) }
                }

                // force this range's I/O here, on this stream, in file-offset order
                let read = selected.values.filter { !leavesUnread($0) }
                if !read.isEmpty { eval(read) }
                state.merge(file: item.file, weights: selected, metadata: metadata)
            }
        } catch {
            state.record(error: error)
        }
    }
    return try state.result()
}

private struct SafetensorsIndex: Decodable {
    let weightMap: [String: String]

    enum CodingKeys: String, CodingKey {
        case weightMap = "weight_map"
    }
}

/// How the safetensors files holding a model's weights are chosen.
///
/// ## See Also
/// - ``ModelConfiguration/weightFileSelection``
public enum WeightFileSelection: Sendable, Equatable {
    /// Use `model.safetensors.index.json` when it names files that exist, otherwise the
    /// conventional `model*.safetensors` (then `weight*.safetensors`) names.
    ///
    /// This is what a well-packaged checkpoint wants and it is the default.
    case automatic

    /// Load every safetensors file in the model directory.
    ///
    /// This is an escape hatch for a checkpoint whose index is known to be wrong in a way
    /// ``automatic`` cannot detect -- an index that names files that all exist but omits
    /// weights the model needs. It loads files that may not belong to this model, and a
    /// stray tensor whose name collides with one the model's `sanitize(weights:)` rewrites
    /// is loaded silently rather than reported, so prefer a model that declares its own
    /// extra files (see ``AdditionalWeightFilesProviding``) where that is possible.
    case allFilesPresent
}

/// The safetensors files in `modelDirectory` that hold the model's weights.
///
/// Only the top level of the directory is considered. Checkpoints keep auxiliary weights that
/// belong to a different module in subdirectories (for example `mlx-community/Qwen3.5-4B-OptiQ-4bit`
/// and its `optiq/mtp.safetensors`), and a nested Hugging Face snapshot cache under a local
/// checkpoint directory would otherwise be pulled in as well.
///
/// With ``WeightFileSelection/automatic`` the files are chosen in this order:
///
/// 1. The files named by `model.safetensors.index.json`, when it exists and every file it names
///    exists. The index is precise about which of several weight files belong to the model, which
///    matters for a repo that ships both a consolidated file and shards.
/// 2. The conventional `model*.safetensors` names, matching `mlx_lm.utils.load_model`. Uploads
///    regularly ship an index carried over from an unquantized source repo that names shards the
///    repo does not contain, and the convention is what those repos actually follow.
/// 3. `weight*.safetensors`, then every safetensors file present, so a directory that follows no
///    convention at all still loads.
///
/// `additionalFiles` names files the model requires that no rule above selects, for example the
/// Jina reranker's `projector.safetensors`. They are appended, so a file the index already names
/// is not loaded twice, and names that are not present are ignored.
///
/// - Parameters:
///   - modelDirectory: directory holding the weight files
///   - selection: how to choose the files, see ``WeightFileSelection``
///   - additionalFiles: file names, relative to `modelDirectory`, to load in addition to the
///     selected ones. See ``AdditionalWeightFilesProviding/additionalWeightFiles``.
package func safetensorWeightURLs(
    in modelDirectory: URL,
    selection: WeightFileSelection = .automatic,
    additionalFiles: [String] = []
) throws -> [URL] {
    let present = try topLevelSafetensorURLs(in: modelDirectory)

    let selected: [URL]
    switch selection {
    case .allFilesPresent:
        selected = present
    case .automatic:
        selected = try indexedWeightURLs(in: modelDirectory) ?? conventionalWeightURLs(in: present)
    }

    var seen = Set(selected.map(\.standardizedFileURL.path))
    var urls = selected
    for name in additionalFiles {
        let url = modelDirectory.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path),
            seen.insert(url.standardizedFileURL.path).inserted
        else {
            continue
        }
        urls.append(url)
    }
    return urls
}

/// The files named by `model.safetensors.index.json`, or `nil` when there is no index or it
/// names a file the directory does not contain.
///
/// Existence is checked against the file system rather than the top-level listing: an index may
/// legitimately map weights into a subdirectory, and that is a deliberate statement about where
/// this model's weights live rather than an unrelated file that happens to be nearby.
private func indexedWeightURLs(in modelDirectory: URL) throws -> [URL]? {
    let indexURL = modelDirectory.appendingPathComponent("model.safetensors.index.json")
    guard FileManager.default.fileExists(atPath: indexURL.path) else {
        return nil
    }

    let data = try Data(contentsOf: indexURL)
    let index = try JSONDecoder().decode(SafetensorsIndex.self, from: data)
    let urls = Set(index.weightMap.values)
        .sorted()
        .map { modelDirectory.appendingPathComponent($0) }

    guard !urls.isEmpty,
        urls.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) })
    else {
        return nil
    }
    return urls
}

/// The conventionally named weight files among `present`, matching `mlx_lm.utils.load_model`'s
/// `model*.safetensors` glob, with `weight*.safetensors` and then everything as fallbacks.
private func conventionalWeightURLs(in present: [URL]) -> [URL] {
    for prefix in ["model", "weight"] {
        let matches = present.filter { $0.lastPathComponent.hasPrefix(prefix) }
        if !matches.isEmpty {
            return matches
        }
    }
    return present
}

private func topLevelSafetensorURLs(in modelDirectory: URL) throws -> [URL] {
    let contents = try contentsOfModelDirectory(modelDirectory)
    return
        contents
        .filter { $0.pathExtension == "safetensors" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
        .map { modelDirectory.appendingPathComponent($0.lastPathComponent) }
}

func contentsOfModelDirectory(
    _ directory: URL, includingPropertiesForKeys keys: [URLResourceKey]? = nil,
    options: FileManager.DirectoryEnumerationOptions = []
) throws -> [URL] {
    try FileManager.default.contentsOfDirectory(
        at: directory.resolvingSymlinksInPath(), includingPropertiesForKeys: keys, options: options)
}

/// Extra `*mtp*.safetensors` files in `modelDirectory` (any depth) that `selected` does not
/// already contain, in a stable order.
private func mtpAddOnWeightURLs(in modelDirectory: URL, excluding selected: [URL]) -> [URL] {
    let selectedPaths = Set(selected.map { $0.standardizedFileURL.path })
    guard
        let enumerator = FileManager.default.enumerator(
            at: modelDirectory, includingPropertiesForKeys: nil)
    else { return [] }
    var urls = [URL]()
    for case let url as URL in enumerator {
        if url.pathExtension == "safetensors",
            url.lastPathComponent.lowercased().contains("mtp"),
            !selectedPaths.contains(url.standardizedFileURL.path)
        {
            urls.append(url)
        }
    }
    return urls.sorted { $0.path < $1.path }
}

/// Like ``loadModelCheckpoint(urls:excludedNamespaces:)``, but reads each file serially and
/// leaves the tensors lazy, so nothing is paged in until it is used.
private func loadModelCheckpointLazily(urls: [URL], excludedNamespaces: [String]) throws
    -> ModelCheckpoint
{
    let exclusions = CheckpointNameMapping(excludedNamespaces.map { .excludePrefix($0) })
    var weights = [String: MLXArray]()
    var weightMetadata = [String: [String: String]]()
    var firstMetadata = [String: String]()
    for url in urls {
        try ModelLoadCancellation.current?.check()
        let (fileWeights, metadata) = try loadArraysAndMetadata(url: url)
        let included = fileWeights.filter { exclusions.mapName($0.key) != nil }
        weights.merge(included) { _, new in new }
        for name in included.keys { weightMetadata[name] = metadata }
        if firstMetadata.isEmpty { firstMetadata = metadata }
    }
    return ModelCheckpoint(
        weights: weights, metadata: firstMetadata, weightMetadata: weightMetadata)
}

/// Load model weights.
///
/// This is typically called via ``GenericModelFactory/load(from:using:configuration:useLatest:progress:)``.
/// This function loads model weight `safetensor` files in the given `modelDirectory`,
/// calls ``BaseLanguageModel/prepareCheckpoint(_:)`` to allow per-model preprocessing,
/// applies optional quantization, and
/// updates the model with the weights. Derived inference-only state is prepared after the
/// checkpoint update and before the model is evaluated and returned to callers.
///
/// The weight files are chosen from `model.safetensors.index.json` when it names files that
/// exist, and otherwise by the conventional `model*.safetensors` names. A model can name extra
/// files it needs by conforming to ``AdditionalWeightFilesProviding``, and a caller can override
/// the choice with ``ModelConfiguration/weightFileSelection``.
///
/// The model loads without the `excludedComponents` it supports, see
/// ``ModelComponentsProviding``. Its on-demand components load the first time an input
/// needs them, unless `componentLoading` is ``ComponentLoading/immediate``. Tensors of components
/// that do not load now and of the model's ``BaseLanguageModel/excludedCheckpointNamespaces`` are
/// not read.
///
/// Supported frozen tables declared by ``InputOnlyEmbeddingsProviding`` use file-backed
/// storage when the checkpoint is larger than the recommended GPU working set. Select
/// ``EmbeddingStoragePolicy/backed`` or ``EmbeddingStoragePolicy/resident`` to choose.
///
/// - Important: Do not rewrite or truncate mapped checkpoint files while the model is in use.
public func loadWeights(
    modelDirectory: URL, model: BaseLanguageModel,
    quantization: BaseConfiguration.Quantization? = nil,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization? = nil,
    lazyLoad: Bool = false,
    weightFileSelection: WeightFileSelection = .automatic,
    excludedComponents: Set<ModelComponent> = [],
    componentLoading: ComponentLoading = .onFirstUse,
    embeddingStorage: EmbeddingStoragePolicy = .automatic
) throws {
    let streamsThisModel = ExpertStreamingConfig.shared.isStreaming(modelDirectory: modelDirectory)
    if ExpertStreamingConfig.shared.isEnabled, !streamsThisModel {
        // Expected for a draft/assistant model. For the main model it means streaming
        // was activated for a different path, and this load keeps every expert resident.
        print(
            "[MLXLMCommon] Expert streaming is active for \(ExpertStreamingConfig.shared.modelDirectory?.path ?? "?"); loading \(modelDirectory.path) without streaming."
        )
    }
    let additionalFiles = (model as? any AdditionalWeightFilesProviding)?.additionalWeightFiles
    let weightURLs = try safetensorWeightURLs(
        in: modelDirectory,
        selection: weightFileSelection,
        additionalFiles: additionalFiles ?? [])
    let perLayerQuantization =
        perLayerQuantization
        ?? quantization.map { .init(quantization: $0, perLayerQuantization: [:]) }
    try ModelLoadCancellation.current?.check()
    let excludedNamespaces =
        try prepareComponents(
            of: model, urls: weightURLs, excluded: excludedComponents,
            loading: componentLoading, perLayerQuantization: perLayerQuantization)
        + model.excludedCheckpointNamespaces
    // MTP add-ons (e.g. Qwen3.5/3.6-OptiQ's `optiq/mtp.safetensors`) live in a
    // subdirectory `safetensorWeightURLs` deliberately excludes by default (see its
    // doc comment above, which cites this exact checkpoint) — unconditionally loading
    // such a stray file previously produced silent norm-shift corruption (SwiftLM
    // issue #118: every RMSNorm weight shifted by 1, producing noise with no error) and
    // broke the VLM path outright with `Unhandled keys ["mtp"]`. Retained only when the
    // user explicitly asks for the MTP heads via SWIFTLM_MTP_ENABLE. They go last so
    // their tensors override same-named ones in the selected files, as before.
    let loadURLs =
        weightURLs
        + (MTPConfig.retainMTPWeights
            ? mtpAddOnWeightURLs(in: modelDirectory, excluding: weightURLs) : [])
    // Streaming and lazy loads keep their tables in memory unless the caller asks otherwise.
    // File-backed tables add reads during the forward pass and are untested with streaming,
    // and a lazy load would leave the tensors held back for mapping unread until first use.
    let embeddingStorage =
        ((streamsThisModel || lazyLoad) && embeddingStorage == .automatic
            ? .resident : embeddingStorage)
        .resolved(
            checkpointBytes: weightURLs.reduce(0) {
                $0 + ((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
            },
            workingSetBytes: GPU.maxRecommendedWorkingSetBytes())
    // The mapping must cover the same files, in the same order, as the load below.
    var checkpointStorage = CheckpointTensorStorage(
        model: model, policy: embeddingStorage, urls: loadURLs)
    // Scope the checkpoint so tensors that quantization and the update replace are freed
    // before materialization (upstream 4c21c84). The streaming tail below reads no checkpoint.
    do {
        var checkpoint =
            streamsThisModel
            // Load lazily: the concurrent loader reads every tensor, including the experts
            // that SSD streaming pages in on demand, which fills RAM and pushes into swap.
            ? try loadModelCheckpointLazily(
                urls: loadURLs, excludedNamespaces: excludedNamespaces)
            : try loadModelCheckpoint(
                urls: loadURLs, excludedNamespaces: excludedNamespaces,
                leavesUnread: checkpointStorage?.isCandidate ?? { @Sendable _ in false })
        checkpointStorage?.record(checkpoint.weights)
        checkpoint.perLayerQuantization = perLayerQuantization
        // upstream-watch: SharpAI addition, see ModelCheckpoint.modelDirectory.
        checkpoint.modelDirectory = modelDirectory
        // per-model cleanup (models can inspect metadata to customize behavior)
        checkpoint = try model.prepareCheckpoint(checkpoint)
        try ModelLoadCancellation.current?.check()
        if let checkpointStorage {
            checkpoint = checkpointStorage.backTables(in: checkpoint, of: model)
        }

        var weights = checkpoint.weights

        // ExpertStreamingConfig: Initialize the ExpertStreamerManager when streaming is active.
        // On macOS: pread() from NVMe at ~5 GB/s.
        // On iOS:   mmap page-cache from APFS at ~2-3 GB/s — same struct, different bandwidth.
        if streamsThisModel {
            ExpertStreamerManager.shared = ExpertStreamerManager(modelDirectory: modelDirectory)
        }

        // quantize if needed
        if let perLayerQuantization = checkpoint.perLayerQuantization {
            quantize(model: model) { path, module in
                if weights["\(path).scales"] != nil {
                    // Normalize MTP module paths: the Swift module tree indexes MTP
                    // prediction layers as "mtp.<depth>.layers...." (e.g. "mtp.0.layers...."
                    // for the first/only next-token-prediction depth), but checkpoints
                    // declare their per-layer quantization overrides keyed as
                    // "mtp.layers...." (no depth index) — mirroring the equivalent
                    // ".mtp.0." -> ".mtp." normalization already applied to weight-key
                    // remapping earlier in this file. Without this, MTP-head modules
                    // (which are commonly quantized at a different bit-width than the
                    // main model, e.g. a uniform 8-bit MTP head layered on a mixed
                    // 4/5/6-bit main model) silently fall through to the top-level
                    // default and crash quantized_matmul on a genuine shape mismatch.
                    let dict = perLayerQuantization.perLayerQuantization
                    let mtpNormalizedPath = path.replacingOccurrences(
                        of: #"\.mtp\.\d+\."#, with: ".mtp.", options: .regularExpression)
                    let routerNormalizedPath = path.replacingOccurrences(
                        of: ".experts.router.", with: ".router.")
                    if let opt = dict[path]
                        ?? dict["language_model.\(path)"]
                        ?? dict[mtpNormalizedPath]
                        ?? dict["language_model.\(mtpNormalizedPath)"]
                        ?? dict[routerNormalizedPath]
                        ?? dict["language_model.\(routerNormalizedPath)"]
                    {
                        switch opt {
                        case .skip: return nil
                        case .quantize(let q): return q.asTuple
                        }
                    }
                    return perLayerQuantization.quantization?.asTuple
                } else {
                    return nil
                }
            }
        }

        // Extract weight_scale_inv for switch_mlp layers BEFORE update to avoid Unhandled Keys
        var stackedScales = [String: MLXArray]()
        for key in weights.keys {
            if key.contains(".switch_mlp.") && key.hasSuffix(".weight_scale_inv") {
                if let val = weights[key] {
                    stackedScales[key] = val
                    weights.removeValue(forKey: key)
                }
            }
        }

        // apply the loaded weights
        // When SSD streaming is active, expert weights are intentionally absent from `weights`
        // (they are paged from NVMe on demand). Using .all would reject the load.
        // .noUnusedKeys still catches genuinely stray/misspelled keys without requiring
        // every @ModuleInfo slot to be populated up-front.
        let parameters = ModuleParameters.unflattened(weights)
        if streamsThisModel {
            // Expert weights are intentionally absent — paged from SSD on demand.
            // .noUnusedKeys still rejects stray/misspelled keys without requiring
            // every @ModuleInfo slot to be pre-populated.
            try model.update(parameters: parameters, verify: .noUnusedKeys)
        } else {
            try model.update(parameters: parameters, verify: .all)
        }

        if streamsThisModel {
            // Assign tensorName to each QuantizedSwitchLinear.
            //
            // CRITICAL: tensorName must be the ORIGINAL key in the safetensors shard
            // (before sanitize() strips VLM wrapper prefixes like "language_model."),
            // because BOTH ExpertStreamerManager.getFile() and the C++ streamedGatherMM
            // pread() use this key to locate the tensor bytes within the shard file.
            //
            // Example for Mistral4:
            //   post-sanitize path → "model.layers.0.mlp.switch_mlp.gate_proj"
            //   original shard key → "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"
            //
            // We probe the ExpertStreamerManager weight map with common VLM prefixes
            // and fall back to the bare path if none match.
            let knownPrefixes = ["language_model.", "model.language_model.", ""]
            for (path, module) in model.leafModules().flattened() {
                if let sl = module as? SwitchLinear {
                    let bareName = "\(path).weight"
                
                    // First, check for unstacked format (e.g. Qwen FP8: "experts.N.gate_proj")
                    if bareName.contains(".switch_mlp.") {
                        let unstackedBaseName = bareName.replacingOccurrences(of: ".switch_mlp.", with: ".experts.")
                        let expert0Name = unstackedBaseName.replacingOccurrences(of: ".experts.", with: ".experts.0.")
                        var stripped0Name = expert0Name.replacingOccurrences(of: "language_model.model.", with: "")
                        stripped0Name = stripped0Name.replacingOccurrences(of: "language_model.", with: "")
                        stripped0Name = stripped0Name.replacingOccurrences(of: "model.", with: "")
                        let strippedMtpName = stripped0Name.replacingOccurrences(of: ".mtp.0.", with: ".mtp.")
                    
                        let allPrefixes = ["", "model.", "language_model.", "model.language_model."]
                        let candidates = [expert0Name, stripped0Name, strippedMtpName] + allPrefixes.map { $0 + stripped0Name } + allPrefixes.map { $0 + strippedMtpName }
                        var foundUnstacked = false
                        var matchedCandidate = ""
                    
                        for candidate in candidates {
                            if ExpertStreamerManager.shared?.getFile(for: candidate) != nil {
                                foundUnstacked = true
                                matchedCandidate = candidate
                                var map = [Int: (path: String, tensorName: String)]()
                                for i in 0 ..< sl.numExperts {
                                    let c = candidate.replacingOccurrences(of: ".experts.0.", with: ".experts.\(i).")
                                    if let file = ExpertStreamerManager.shared?.getFile(for: c),
                                       let dir = ExpertStreamingConfig.shared.modelDirectory {
                                        map[i] = (dir.appendingPathComponent(file).path, c)
                                    }
                                }
                                sl.unstackedSSDMap = map
                            
                                break
                            }
                        }
                    
                        // ALWAYS check if we have a stacked scale tensor for switch_mlp
                        let scaleKey = path + ".weight_scale_inv"

                        if let scaleTensor = stackedScales[scaleKey] {

                            if !foundUnstacked {
                                print("[Load] WARNING: foundUnstacked is FALSE for \(scaleKey)!!! Forcing weightScaleInv.")
                            }
                            sl.weightScaleInv = scaleTensor
                        }
                    
                        if foundUnstacked { continue }
                    }

                    // Normal stacked format
                    var strippedBareName = bareName.replacingOccurrences(of: "language_model.model.", with: "")
                    strippedBareName = strippedBareName.replacingOccurrences(of: "language_model.", with: "")
                    strippedBareName = strippedBareName.replacingOccurrences(of: "model.", with: "")
                    let strippedMtpBareName = strippedBareName.replacingOccurrences(of: ".mtp.0.", with: ".mtp.")
                
                    let allPrefixes = ["", "model.", "language_model.", "model.language_model."]
                    let normalCandidates = [bareName, strippedBareName, strippedMtpBareName] + allPrefixes.map { $0 + strippedBareName } + allPrefixes.map { $0 + strippedMtpBareName }
                
                    let originalKey = normalCandidates
                        .first { ExpertStreamerManager.shared?.getFile(for: $0) != nil }
                        ?? bareName  // fallback: use bare name
                    sl.tensorName = originalKey
                }
            }
        }
    }
    // Runs after the checkpoint is released, so old embedding buffers can be reclaimed.
    let preparedEmbeddings = prepareEmbeddingStorage(
        in: model, policy: embeddingStorage, checkpoint: checkpointStorage)
    checkpointStorage = nil

    // Build derived inference-only state and realize the model while the loader
    // still has exclusive access. Forward passes must remain read-only.
    if !lazyLoad {
        materializeModelForInference(model)
    } else if streamsThisModel {
        materializeNonExpertWeights(model)
    }
    if preparedEmbeddings > 0 { Memory.clearCache() }
}

/// Read every non-expert weight of an SSD-streaming model into memory before serving.
///
/// Streaming loads lazily, so each weight is still an unevaluated `Load` node. Its file read
/// runs on a CPU stream, and a GPU op that consumes it waits on an event inside its command
/// buffer. On a cold page cache (or a slow external disk) the first forward pass can keep
/// that command buffer waiting past the GPU watchdog, which kills the process with
/// `kIOGPUCommandBufferCallbackErrorTimeout`. Evaluating the weights here moves those reads
/// ahead of any GPU work.
///
/// The `SwitchLinear` expert `weight` tensors are skipped: they are placeholders paged from
/// SSD on demand, and evaluating them would allocate the full expert stack in RAM. Their
/// scales and biases are small and are read normally.
func materializeNonExpertWeights(_ model: Module) {
    var expertWeightKeys = Set<String>()
    for (path, module) in model.leafModules().flattened() where module is SwitchLinear {
        expertWeightKeys.insert(path + ".weight")
    }
    let arrays = model.parameters().flattened()
        .filter { !expertWeightKeys.contains($0.0) }
        .map { $0.1 }
    eval(arrays)
}

/// Quantize the layers `checkpoint` has scales for, then update `module` with strict validation.
func applyCheckpoint(_ checkpoint: ModelCheckpoint, to module: Module) throws {
    let weights = checkpoint.weights
    if let perLayerQuantization = checkpoint.perLayerQuantization {
        quantize(model: module) { path, _ in
            guard weights["\(path).scales"] != nil else { return nil }
            return perLayerQuantization.quantization(layer: path)?.asTuple
        }
    }
    try module.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
}

/// Async variant of
/// ``loadWeights(modelDirectory:model:quantization:perLayerQuantization:weightFileSelection:excludedComponents:componentLoading:embeddingStorage:)-1uqs8``.
///
/// Loading blocks its thread on file I/O and fans out with `DispatchQueue.concurrentPerform`.
/// Swift concurrency's cooperative threads must never block, so this overload runs the load
/// on a global queue and suspends the caller instead. Async callers resolve to this overload;
/// the synchronous one remains for synchronous code such as model conversion.
///
/// Cancelling the task stops the load before its next read and throws `CancellationError`.
/// A model whose load was cancelled may be partly prepared; discard it.
public func loadWeights(
    modelDirectory: URL, model: BaseLanguageModel,
    quantization: BaseConfiguration.Quantization? = nil,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization? = nil,
    lazyLoad: Bool = false,
    weightFileSelection: WeightFileSelection = .automatic,
    excludedComponents: Set<ModelComponent> = [],
    componentLoading: ComponentLoading = .onFirstUse,
    embeddingStorage: EmbeddingStoragePolicy = .automatic
) async throws {
    let model = SendableBox(model)
    let progress = ModelLoadProgressScope.reporter
    let cancellation = ModelLoadCancellation()
    try await withTaskCancellationHandler {
        try await withCheckedThrowingContinuation {
            (continuation: CheckedContinuation<Void, any Error>) in
            DispatchQueue.global(qos: .userInitiated).async {
                // The caller's withError, task locals and cancellation do not reach this thread.
                continuation.resume(
                    with: Result {
                        try ModelLoadProgressScope.$reporter.withValue(progress) {
                            try ModelLoadCancellation.$current.withValue(cancellation) {
                                try withLoaderThreadError {
                                    try loadWeights(
                                        modelDirectory: modelDirectory, model: model.consume(),
                                        quantization: quantization,
                                        perLayerQuantization: perLayerQuantization,
                                        lazyLoad: lazyLoad,
                                        weightFileSelection: weightFileSelection,
                                        excludedComponents: excludedComponents,
                                        componentLoading: componentLoading,
                                        embeddingStorage: embeddingStorage)
                                }
                            }
                        }
                    })
            }
        }
    } onCancel: {
        cancellation.cancel()
    }
}

/// Set when the task awaiting an async load is cancelled. The loader runs on other threads, so
/// it checks this flag instead of the task.
final class ModelLoadCancellation: @unchecked Sendable {
    @TaskLocal static var current: ModelLoadCancellation?

    private let lock = NSLock()
    private var cancelled = false

    func cancel() {
        lock.withLock { cancelled = true }
    }

    /// Throws `CancellationError` once cancelled.
    func check() throws {
        if lock.withLock({ cancelled }) { throw CancellationError() }
    }
}

/// Run `body` in an MLX error scope on the current thread. An MLX error is thrown
/// in place of a later error it caused in `body`, such as a shape mismatch.
func withLoaderThreadError<R>(_ body: () throws -> R) throws -> R {
    try withError { mlxError in
        do {
            return try body()
        } catch {
            try mlxError.check()
            throw error
        }
    }
}

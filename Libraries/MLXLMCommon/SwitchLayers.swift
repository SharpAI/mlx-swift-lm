import Foundation
@preconcurrency import MLX
import MLXNN

// Port of https://github.com/ml-explore/mlx-examples/blob/main/llms/mlx_lm/models/switch_layers.py

public let compiledSiluProduct: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { gate, up in
    MLXNN.silu(gate) * up
}

public let compiledGeluApproximateProduct: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { gate, up in
    MLXNN.geluApproximate(gate) * up
}

public let weightedExpertSum: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { outputs, weights in
    (outputs * MLX.expandedDimensions(weights, axis: -1)).sum(axis: -2)
}

public func gatherSort(x: MLXArray, indices: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
    let m = indices.dim(-1)
    let indices = indices.flattened()
    let order = argSort(indices)
    let inverseOrder = argSort(order)

    return (
        x.flattened(start: 0, end: -3)[order.floorDivide(m)],
        indices[order],
        inverseOrder
    )
}

/// Capacity of the per-layer SSD persistent expert buffers for a call routing
/// `needed` expert slots. Regrows when the buffers are smaller than `needed`.
package func persistentBufferPlan(allocated: Int?, needed: Int) -> (regrow: Bool, capacity: Int) {
    guard let allocated else { return (false, needed) }
    return allocated < needed ? (true, needed) : (false, allocated)
}

public func scatterUnsort(x: MLXArray, invOrder: MLXArray, shape: [Int]? = nil) -> MLXArray {
    var x = x[invOrder]
    if let shape {
        x = unflatten(x, axis: 0, shape: shape)
    }
    return x
}


// Shared struct for expert range tracking across projections
public struct ExpertRange: Sendable {
    public let id: Int
    public let start: Int
    public let end: Int
}

/// Fused inverse-permutation and weighted reduction for sorted MoE rows.
///
/// `SwitchGLU` sorts expert assignments before its gathered matrix
/// multiplications. The established path restores a full
/// `[tokens, topK, hidden]` tensor and then reduces `topK`. This kernel reads
/// the sorted rows through the inverse permutation and writes
/// `[tokens, hidden]` directly, avoiding that intermediate allocation.
private let weightedExpertUnsortKernel = MLXFast.metalKernel(
    name: "weighted_expert_unsort",
    inputNames: ["sorted_outputs", "inverse_order", "weights"],
    outputNames: ["output"],
    source: """
            uint feature = thread_position_in_grid.x;
            uint token = thread_position_in_grid.y;

            T accumulator = (T)0;
            const uint assignment_base = token * (uint)K;
            for (uint slot = 0; slot < (uint)K; ++slot) {
                const uint assignment = assignment_base + slot;
                const uint sorted_row = (uint)inverse_order[assignment];
                // Match the legacy bfloat16 multiply-then-reduce rounding.
                const T weighted = (T)(
                    (float)sorted_outputs[sorted_row * threads_per_grid.x + feature]
                    * (float)weights[assignment]);
                accumulator = accumulator + weighted;
            }
            output[token * threads_per_grid.x + feature] = accumulator;
        """,
    ensureRowContiguous: true)

/// Reduce sorted top-8 bfloat16 expert rows without materializing their
/// unsorted assignment tensor. Callers must retain the established path for
/// every unsupported dtype, shape, or training topology.
package func weightedExpertUnsort(
    sortedOutputs: MLXArray,
    inverseOrder: MLXArray,
    weights: MLXArray
) -> MLXArray {
    let hidden = sortedOutputs.dim(1)
    precondition(
        sortedOutputs.ndim == 2 && hidden.isMultiple(of: 64)
            && sortedOutputs.dtype == .bfloat16,
        "weightedExpertUnsort requires bfloat16 [assignments, hidden], hidden % 64 == 0")
    precondition(
        inverseOrder.ndim == 1 && inverseOrder.dtype == .uint32,
        "weightedExpertUnsort requires flat uint32 inverse order")
    precondition(
        weights.ndim == 2 && weights.dim(1) == 8 && weights.size >= 64
            && weights.dtype == .bfloat16,
        "weightedExpertUnsort requires sorted-prefill bfloat16 [tokens, 8]")
    precondition(
        sortedOutputs.dim(0) == weights.size && inverseOrder.size == weights.size,
        "weightedExpertUnsort assignment counts must match")

    let tokens = weights.dim(0)
    return weightedExpertUnsortKernel(
        [sortedOutputs, inverseOrder, weights],
        template: [("T", sortedOutputs.dtype), ("K", 8)],
        grid: (hidden, tokens, 1),
        threadGroup: (64, 4, 1),
        outputShapes: [[tokens, hidden]],
        outputDTypes: [.bfloat16]
    )[0]
}

/// Quantized expert projections benefit from grouping repeated expert routes at smaller batch
/// sizes because each unsorted route can require another quantized weight read. Dense projections
/// retain the higher crossover point, where sorting overhead is more readily amortized.
@inline(__always)
func shouldSortExpertRoutes(routeCount: Int, quantized: Bool) -> Bool {
    routeCount >= (quantized ? 16 : 64)
}

// MARK: - SwitchGLU

open class SwitchGLU: Module, @unchecked Sendable {
    @ModuleInfo(key: "gate_proj") public var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") public var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") public var downProj: SwitchLinear

    let inputDims: Int
    let hiddenDims: Int
    let numExperts: Int
    let activation: (MLXArray) -> MLXArray
    let activationProduct: (@Sendable (MLXArray, MLXArray) -> MLXArray)?

    /// `activation(gate) * up`, as one compiled dispatch when a fused product was supplied.
    @inline(__always)
    func activated(_ gate: MLXArray, _ up: MLXArray) -> MLXArray {
        if let activationProduct { return activationProduct(gate, up) }
        return activation(gate) * up
    }

    // ── Async pipeline state (SSD streaming optimization) ──
    // Persistent buffers: allocated once per layer, reused across tokens.
    // Avoids per-token buffer allocation + eval overhead.
    private var _persistentGate: [MLXArray]?
    private var _persistentUp: [MLXArray]?
    private var _persistentDown: [MLXArray]?
    // Previous token's expert routing per layer for speculative prefetch.
    private var _previousExpertIds: [Int]?

    // ── Cache-slot tunable (env-tunable via `MLX_MOE_CACHE_SLOTS=N`) ──
    // Number of resident expert slots used by SSD-streaming paths that keep
    // experts cached across tokens. Default 16 is a good balance for top-k=8
    // routing on Apple Silicon: enough slack for prev-token spec prefetch +
    // current-token misses without over-pressuring the unified-memory
    // allocator. Larger values trade RAM for hit-rate. Minimum is 6 (must
    // accommodate top-k plus a small eviction margin).
    static let MAX_CACHE_SLOTS: Int = {
        if let v = ProcessInfo.processInfo.environment["MLX_MOE_CACHE_SLOTS"],
           let n = Int(v), n >= 6 {
            return n
        }
        return 16
    }()

    // ── Stacked-buffer fused-matmul fast path (env-gated MLX_MOE_STACKED=1) ──
    // When enabled, allocate a single stacked weight buffer of shape
    // `[CACHE_SLOTS, intermediate, hidden]` per projection (instead of
    // CACHE_SLOTS individual `[1, intermediate, hidden]` buffers) and
    // populate slots via `MLXFast.preadIntoOffset`, which writes one
    // expert into a byte-offset region of the stacked tensor in place.
    //
    // The win is dispatch reduction: `gatherQuantizedMM` runs ONCE per
    // projection per layer (using `rhsIndices = slotPerToken`), instead
    // of `top_k` separate dispatches per projection per layer. On Apple
    // Silicon each Metal dispatch carries ~30 µs of CPU→GPU
    // encode/submit overhead, which dominates per-token compute on
    // SSD-streamed MoE models.
    //
    // Eligible layers: all 3 projections quantized + SSD streaming
    // resolveable + `idx.size <= 32` (single-token generation). Anything
    // else falls through to the existing N-buffer path. The flag is
    // off by default; consumers opt in per launch.
    private static let useStackedBuffers: Bool = {
        let v = ProcessInfo.processInfo.environment["MLX_MOE_STACKED"] ?? ""
        return v == "1" || v.lowercased() == "true"
    }()
    private var _stackedGate: MLXArray?
    private var _stackedUp: MLXArray?
    private var _stackedDown: MLXArray?
    // Per-slot expert occupant; nil means empty.
    private var _slotExpert: [Int?]?
    // Per-slot last-used token counter, used by LRU eviction.
    private var _slotLastUsed: [Int]?
    // Per-layer token counter — incremented per fast-path call.
    private var _tokenCounter: Int = 0
    // Bytes per expert slab in a stacked buffer; computed once on cold init.
    private var _stackedBytesPerExpert: Int = 0
    private var _stackedDownBytesPerExpert: Int = 0

    // ── Fused gate+up SwiGLU mode (env-gated MLX_MOE_FUSE_GATEUP=1) ──
    // SwiGLU MLP is `silu(gate(x)) * up(x)`; gate and up are independent
    // matmuls of identical shape. When enabled (and useStackedBuffers is
    // also enabled), allocate ONE combined buffer of shape
    // `[CACHE_SLOTS, 2 * intermediate, hidden]` and write each expert's
    // gate weights into the first half of its slot and up weights into
    // the second half (offsets `slot * 2 * bpe` and `slot * 2 * bpe + bpe`).
    // A single `gatherQuantizedMM` then produces `[..., 2 * intermediate]`,
    // which is split into the two halves and fed into `silu(g) * u`.
    //
    // Saves ONE projection-level dispatch per layer per token (the gate
    // and up matmuls collapse into one). Requires useStackedBuffers; no
    // effect on the legacy N-buffer or non-stacked paths.
    private static let useFusedGateUp: Bool = {
        let v = ProcessInfo.processInfo.environment["MLX_MOE_FUSE_GATEUP"] ?? ""
        return v == "1" || v.lowercased() == "true"
    }()
    private var _stackedGateUp: MLXArray?
    // Pre-concatenated gate+up scales/biases along the intermediate axis,
    // computed once at cold init so the runtime `MLX.take` is a single op.
    private var _combinedGateUpScales: MLXArray?
    private var _combinedGateUpBiases: MLXArray?
    // Bytes for ONE projection (gate or up) per slot in the combined buffer;
    // total bytes per slot = 2 * _stackedGateUpBytesPerProj.
    private var _stackedGateUpBytesPerProj: Int = 0

    public init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        bias: Bool = false
    ) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self.activation = MLXNN.silu
        self.activationProduct = compiledSiluProduct

        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)
        super.init()
    }

    /// Stacked-buffer fused-matmul fast path. Returns nil if the layer is not
    /// eligible (any projection is non-quantized, missing SSD info, idx.size > 32,
    /// or no slot is available); the caller then falls through to the existing
    /// N-buffer path.
    ///
    /// Cold path allocates one `[CACHE_SLOTS, intermediate, hidden]` weight
    /// buffer per projection. Subsequent calls reuse the buffer; an LRU array
    /// rotates slot occupants; misses are written via `MLXFast.preadIntoOffset`
    /// directly into the slot's byte region. Compute issues a single
    /// `gatherQuantizedMM` per projection per layer (vs. `top_k` per projection
    /// in the legacy path).
    private func runStackedFastPath(x: MLXArray, indices: MLXArray) -> MLXArray? {
        var x = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = true  // SSD path always sorts so expert ranges are contiguous
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort {
            (x, idx, inverseOrder) = gatherSort(x: x, indices: indices)
        }
        guard idx.size <= 32,
              gateProj is QuantizedSwitchLinear,
              upProj is QuantizedSwitchLinear,
              downProj is QuantizedSwitchLinear,
              let gateSSD = gateProj.resolveSSDInfo(),
              let upSSD = upProj.resolveSSDInfo(),
              let downSSD = downProj.resolveSSDInfo() else {
            return nil  // ineligible — fall through to legacy path
        }

        let CACHE_SLOTS = SwitchGLU.MAX_CACHE_SLOTS
        let isFused = SwitchGLU.useFusedGateUp

        if _stackedGate == nil && _stackedGateUp == nil {
            if isFused {
                // Combined gate+up buffer: shape [CACHE_SLOTS, 2*intermediate, hidden].
                _stackedGateUp = MLXArray.zeros(
                    [CACHE_SLOTS, 2 * gateProj.weight.dim(1), gateProj.weight.dim(2)]
                ).asType(gateProj.weight.dtype)
                _stackedDown = MLXArray.zeros(
                    [CACHE_SLOTS, downProj.weight.dim(1), downProj.weight.dim(2)]
                ).asType(downProj.weight.dtype)
                // Pre-concatenate gate+up scales/biases (one-time at cold init).
                if let qGate = gateProj as? QuantizedSwitchLinear, let qUp = upProj as? QuantizedSwitchLinear {
                    _combinedGateUpScales = MLX.concatenated([qGate.scales, qUp.scales], axis: 1)
                    if let gb = qGate.biases, let ub = qUp.biases {
                        _combinedGateUpBiases = MLX.concatenated([gb, ub], axis: 1)
                    }
                }
                _slotExpert = Array(repeating: nil, count: CACHE_SLOTS)
                _slotLastUsed = Array(repeating: 0, count: CACHE_SLOTS)
                _tokenCounter = 0
                var coldEvalList: [MLXArray] = [idx, _stackedGateUp!, _stackedDown!, _combinedGateUpScales!]
                if let cb = _combinedGateUpBiases { coldEvalList.append(cb) }
                MLX.eval(coldEvalList)
                _stackedGateUpBytesPerProj = _stackedGateUp!.nbytes / CACHE_SLOTS / 2
                _stackedBytesPerExpert = _stackedGateUpBytesPerProj
                _stackedDownBytesPerExpert = _stackedDown!.nbytes / CACHE_SLOTS
            } else {
                _stackedGate = MLXArray.zeros(
                    [CACHE_SLOTS, gateProj.weight.dim(1), gateProj.weight.dim(2)]
                ).asType(gateProj.weight.dtype)
                _stackedUp = MLXArray.zeros(
                    [CACHE_SLOTS, upProj.weight.dim(1), upProj.weight.dim(2)]
                ).asType(upProj.weight.dtype)
                _stackedDown = MLXArray.zeros(
                    [CACHE_SLOTS, downProj.weight.dim(1), downProj.weight.dim(2)]
                ).asType(downProj.weight.dtype)
                _slotExpert = Array(repeating: nil, count: CACHE_SLOTS)
                _slotLastUsed = Array(repeating: 0, count: CACHE_SLOTS)
                _tokenCounter = 0
                MLX.eval([idx, _stackedGate!, _stackedUp!, _stackedDown!])
                _stackedBytesPerExpert = _stackedGate!.nbytes / CACHE_SLOTS
                _stackedDownBytesPerExpert = _stackedDown!.nbytes / CACHE_SLOTS
            }
        } else {
            // Warm path: kick off GPU work asynchronously while we
            // speculatively prefetch the prev-token's experts. The pread
            // overlaps with the GPU-side resolution of `idx`.
            asyncEval(idx)
        }
        _tokenCounter += 1

        // ── Speculative prefetch: pre-load prev-token's experts that are
        //    NOT already cached, evicting LRU slots and pre-claiming them so
        //    the current-token resolution sees them as hits. Token-to-token
        //    expert overlap is high in steady-state generation, so most of
        //    this work pays off on the same call.
        var expertToSlotPre = [Int: Int]()
        for (slot, eid) in _slotExpert!.enumerated() {
            if let eid = eid { expertToSlotPre[eid] = slot }
        }
        func pickPrefetchSlot(excluding claimed: Set<Int>) -> Int {
            for s in 0..<CACHE_SLOTS {
                if claimed.contains(s) { continue }
                if _slotExpert![s] == nil { return s }
            }
            var bestSlot = -1, bestTs = Int.max
            for s in 0..<CACHE_SLOTS {
                if claimed.contains(s) { continue }
                if _slotLastUsed![s] < bestTs {
                    bestTs = _slotLastUsed![s]; bestSlot = s
                }
            }
            return bestSlot
        }
        var specTargets: [(slot: Int, expertId: Int)] = []
        if let prevIds = _previousExpertIds {
            var specClaimed = Set<Int>()
            for eid in prevIds {
                if expertToSlotPre[eid] != nil { continue }  // already cached
                let slot = pickPrefetchSlot(excluding: specClaimed)
                if slot < 0 { break }  // shouldn't happen — CACHE_SLOTS > top_k
                if let old = _slotExpert![slot] { expertToSlotPre.removeValue(forKey: old) }
                _slotExpert![slot] = eid  // claim slot speculatively
                expertToSlotPre[eid] = slot
                specClaimed.insert(slot)
                specTargets.append((slot, eid))
            }
        }
        if !specTargets.isEmpty {
            let bpe = _stackedBytesPerExpert
            let downBpe = _stackedDownBytesPerExpert
            let errState = ThreadSafeError()
            DispatchQueue.concurrentPerform(iterations: specTargets.count * 3) { [specTargets] i in
                errState.catchError {
                let mIdx = i / 3
                let proj = i % 3
                let info = specTargets[mIdx]
                switch proj {
                case 0:
                    let ssd = self.gateProj.resolveSSDInfo(expertIndex: info.expertId) ?? (gateSSD.path, gateSSD.tensorName, UInt32(info.expertId))
                    if isFused {
                        // Gate -> first half of slot in combined buffer.
                        let off = info.slot * 2 * bpe
                        MLXFast.preadIntoOffset(self._stackedGateUp!, safetensorsPath: ssd.path,
                                                tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: off)
                    } else {
                        MLXFast.preadIntoOffset(self._stackedGate!, safetensorsPath: ssd.path,
                                                tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: info.slot * bpe)
                    }
                case 1:
                    let ssd = self.upProj.resolveSSDInfo(expertIndex: info.expertId) ?? (upSSD.path, upSSD.tensorName, UInt32(info.expertId))
                    if isFused {
                        // Up -> second half of slot in combined buffer.
                        let off = info.slot * 2 * bpe + bpe
                        MLXFast.preadIntoOffset(self._stackedGateUp!, safetensorsPath: ssd.path,
                                                tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: off)
                    } else {
                        MLXFast.preadIntoOffset(self._stackedUp!, safetensorsPath: ssd.path,
                                                tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: info.slot * bpe)
                    }
                default:
                    let ssd = self.downProj.resolveSSDInfo(expertIndex: info.expertId) ?? (downSSD.path, downSSD.tensorName, UInt32(info.expertId))
                    MLXFast.preadIntoOffset(self._stackedDown!, safetensorsPath: ssd.path,
                                            tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: info.slot * downBpe)
                }
                }
            }
            errState.check()
        }

        if idx.size == 0 {
            var outShape = x.shape
            outShape[outShape.count - 1] = downProj.outputDims
            let result = MLXArray.zeros(outShape).asType(.float16)
            if doSort {
                return MLX.squeezed(scatterUnsort(x: result, invOrder: inverseOrder, shape: indices.shape), axis: -2)
            }
            return MLX.squeezed(result, axis: -2)
        }

        // Parse routing — `idx.asArray()` is the actual sync point on GPU.
        // By now, GPU work (current attention + router) is mostly done, AND
        // most of this token's experts are already in cache via spec prefetch.
        let cpuIndices = idx.asArray(UInt32.self)
        var ranges = [ExpertRange]()
        var startIdx = 0
        while startIdx < cpuIndices.count {
            let eid = Int(cpuIndices[startIdx])
            var endIdx = startIdx + 1
            while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
            ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
            startIdx = endIdx
        }

        // ── LRU resolution: route each range to a slot ──
        var expertToSlot = [Int: Int]()
        for (slot, eid) in _slotExpert!.enumerated() {
            if let eid = eid { expertToSlot[eid] = slot }
        }
        func pickEvictionSlot(excluding claimed: Set<Int>) -> Int {
            for s in 0..<CACHE_SLOTS {
                if claimed.contains(s) { continue }
                if _slotExpert![s] == nil { return s }
            }
            var bestSlot = -1, bestTs = Int.max
            for s in 0..<CACHE_SLOTS {
                if claimed.contains(s) { continue }
                if _slotLastUsed![s] < bestTs {
                    bestTs = _slotLastUsed![s]; bestSlot = s
                }
            }
            return bestSlot
        }
        var slotForRange: [Int] = []
        var missesNeedingPread: [(slot: Int, expertId: Int)] = []
        var claimedSlots = Set<Int>()
        for r in ranges {
            if let slot = expertToSlot[r.id], !claimedSlots.contains(slot) {
                slotForRange.append(slot)
                claimedSlots.insert(slot)
                _slotLastUsed![slot] = _tokenCounter
            } else {
                let slot = pickEvictionSlot(excluding: claimedSlots)
                if slot < 0 { return nil }  // no slot available; fall back
                if let old = _slotExpert![slot] { expertToSlot.removeValue(forKey: old) }
                _slotExpert![slot] = r.id
                expertToSlot[r.id] = slot
                _slotLastUsed![slot] = _tokenCounter
                claimedSlots.insert(slot)
                slotForRange.append(slot)
                missesNeedingPread.append((slot, r.id))
            }
        }

        // ── Pread misses into stacked-buffer slots ──
        if !missesNeedingPread.isEmpty {
            let bpe = _stackedBytesPerExpert
            let downBpe = _stackedDownBytesPerExpert
            
            // SYNCHRONIZATION POINT
            // Ensure the GPU has finished reading the stacked buffers from the previous token's
            // computeExpertsFused before we overwrite those slots with new expert weights from the SSD.
            Stream.gpu.synchronize()
            print("[SwitchLayers] SSD Sync: GPU drained. Misses=\(missesNeedingPread.count)")
            fflush(stdout)
            
            let errState = ThreadSafeError()
            DispatchQueue.concurrentPerform(iterations: missesNeedingPread.count * 3) { [missesNeedingPread] i in
                errState.catchError {
                let mIdx = i / 3
                let proj = i % 3
                let info = missesNeedingPread[mIdx]
                switch proj {
                case 0:
                    let ssd = self.gateProj.resolveSSDInfo(expertIndex: info.expertId) ?? (gateSSD.path, gateSSD.tensorName, UInt32(info.expertId))
                    if isFused {
                        let off = info.slot * 2 * bpe
                        MLXFast.preadIntoOffset(self._stackedGateUp!, safetensorsPath: ssd.path,
                                                tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: off)
                    } else {
                        MLXFast.preadIntoOffset(self._stackedGate!, safetensorsPath: ssd.path,
                                                tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: info.slot * bpe)
                    }
                case 1:
                    let ssd = self.upProj.resolveSSDInfo(expertIndex: info.expertId) ?? (upSSD.path, upSSD.tensorName, UInt32(info.expertId))
                    if isFused {
                        let off = info.slot * 2 * bpe + bpe
                        MLXFast.preadIntoOffset(self._stackedGateUp!, safetensorsPath: ssd.path,
                                                tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: off)
                    } else {
                        MLXFast.preadIntoOffset(self._stackedUp!, safetensorsPath: ssd.path,
                                                tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: info.slot * bpe)
                    }
                default:
                    let ssd = self.downProj.resolveSSDInfo(expertIndex: info.expertId) ?? (downSSD.path, downSSD.tensorName, UInt32(info.expertId))
                    MLXFast.preadIntoOffset(self._stackedDown!, safetensorsPath: ssd.path,
                                            tensorName: ssd.tensorName, expertIndex: ssd.readIndex, dstOffset: info.slot * downBpe)
                }
                }
            }
            errState.check()
        }
        _previousExpertIds = ranges.map { $0.id }

        // ── Build slotPerToken + slotExperts arrays for fused compute ──
        var slotPerTokenArr = [Int32](repeating: 0, count: cpuIndices.count)
        for (rIdx, r) in ranges.enumerated() {
            let s = Int32(slotForRange[rIdx])
            for t in r.start..<r.end { slotPerTokenArr[t] = s }
        }
        let slotPerToken = MLXArray(slotPerTokenArr).asType(.uint32)
        let slotExperts = _slotExpert!.map { Int32($0 ?? 0) }

        // ── Fused compute: ONE gatherQuantizedMM per projection ──
        let intermediate: MLXArray
        if isFused {
            // SINGLE matmul over combined gate+up buffer; split the output into halves.
            let (xGate, xUp) = self.runFusedGateUpMatmul(
                x: x,
                gateProj: gateProj,
                slotPerToken: slotPerToken,
                slotExperts: slotExperts)
            intermediate = activated(xGate, xUp)
        } else {
            let xGate = gateProj.computeExpertsFused(x, stackedBuffer: _stackedGate!,
                                                  slotPerToken: slotPerToken, slotExperts: slotExperts)
            let xUp = upProj.computeExpertsFused(x, stackedBuffer: _stackedUp!,
                                              slotPerToken: slotPerToken, slotExperts: slotExperts)
            intermediate = activated(xGate, xUp)
        }
        x = downProj.computeExpertsFused(intermediate, stackedBuffer: _stackedDown!,
                                      slotPerToken: slotPerToken, slotExperts: slotExperts)

        if doSort {
            return MLX.squeezed(scatterUnsort(x: x, invOrder: inverseOrder, shape: indices.shape), axis: -2)
        }
        return MLX.squeezed(x, axis: -2)
    }

    /// Single fused `gatherQuantizedMM` over the combined `_stackedGateUp`
    /// buffer (shape `[CACHE_SLOTS, 2 * intermediate, hidden]`), then splits
    /// the output `[..., 2 * intermediate]` into `(xGate, xUp)` halves.
    ///
    /// Pre-conditions (guaranteed by `runStackedFastPath` cold init when
    /// `useFusedGateUp` is true):
    ///   - `_stackedGateUp` populated with gate -> first half, up -> second half per slot
    ///   - `_combinedGateUpScales` = `concat(gateProj.scales, upProj.scales, axis: 1)`
    ///   - `_combinedGateUpBiases` = `concat(gateProj.biases, upProj.biases, axis: 1)` (or nil)
    private func runFusedGateUpMatmul(
        x: MLXArray,
        gateProj: SwitchLinear,
        slotPerToken: MLXArray,
        slotExperts: [Int32]
    ) -> (MLXArray, MLXArray) {
        let qGate = gateProj as! QuantizedSwitchLinear
        let slotExpertsMLX = MLXArray(slotExperts).asType(.uint32)
        // Gather the combined scales/biases for the experts currently in our slots.
        // _combinedGateUpScales is [numExperts, 2 * intermediate, hidden / groupSize].
        let stackedScales = MLX.take(_combinedGateUpScales!, slotExpertsMLX, axis: 0)
        var stackedBiases: MLXArray? = nil
        if let cb = _combinedGateUpBiases {
            stackedBiases = MLX.take(cb, slotExpertsMLX, axis: 0)
        }

        // ONE dispatch instead of two.
        // slotPerToken holds LRU cache-slot ids: grouped in runs but not ascending, so they must not
        // be declared sorted (mlx core 0.32 requires ascending ids for sortedIndices: true).
        let combined = MLX.gatherQuantizedMM(
            x, _stackedGateUp!,
            scales: stackedScales,
            biases: stackedBiases,
            rhsIndices: slotPerToken,
            transpose: true,
            groupSize: qGate.groupSize, bits: qGate.bits, mode: qGate.mode, sortedIndices: false
        )

        // Split [..., 2 * intermediate] into (xGate, xUp).
        let interDim = qGate.outputDims
        let leadingShape = Array(x.shape.dropLast())
        var combinedReshaped = combined
        let canonicalCombined = leadingShape + [2 * interDim]
        if combinedReshaped.shape != canonicalCombined {
            combinedReshaped = combinedReshaped.reshaped(canonicalCombined)
        }
        let xGate = combinedReshaped[.ellipsis, 0 ..< interDim]
        let xUp = combinedReshaped[.ellipsis, interDim ..< 2 * interDim]
        return (xGate, xUp)
    }

    public func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        // ── FP8 Memory-Resident Path ──
        // FP8 models are fully loaded in memory (35GB fits in 64GB UMA).
        // Bypass the SSD streaming / BATCH path completely, which is built for
        // QuantizedSwitchLinear and eager BF16 dequantization.
        let isFP8 = gateProj.weightScaleInv != nil && !ExpertStreamingConfig.shared.isEnabled
        if isFP8 {
            var xSorted = MLX.expandedDimensions(x, axes: [-2, -3])
            var idx = indices
            var inverseOrder = MLXArray()
            
            let doSort = indices.size >= 64
            if doSort {
                (xSorted, idx, inverseOrder) = gatherSort(x: xSorted, indices: indices)
            }
            
            let xGate = gateProj(xSorted, idx, sortedIndices: doSort)
            let xUp = upProj(xSorted, idx, sortedIndices: doSort)
            let intermediate = activated(xGate, xUp)
            let result = downProj(intermediate, idx, sortedIndices: doSort)
            
            if doSort {
                let scattered = scatterUnsort(x: result, invOrder: inverseOrder, shape: indices.shape)
                return scattered.dim(-2) == 1 ? MLX.squeezed(scattered, axis: -2) : scattered
            }
            return result.dim(-2) == 1 ? MLX.squeezed(result, axis: -2) : result
        }

        // Stacked-buffer fused-matmul fast path (env-gated MLX_MOE_STACKED=1).
        // Early-out into the stacked path when applicable; otherwise fall
        // through to the existing SSD-streaming / legacy code below.
        if SwitchGLU.useStackedBuffers,
           ExpertStreamingConfig.shared.isEnabled,
           let result = self.runStackedFastPath(x: x, indices: indices) {
            return result
        }

        var projected = projectExperts(x, indices)
        if let inverseOrder = projected.inverseOrder {
            projected.output = scatterUnsort(
                x: projected.output, invOrder: inverseOrder, shape: indices.shape)
        }
        return MLX.squeezed(projected.output, axis: -2)
    }

    /// Initializer for a custom expert activation (e.g. GELU-based experts).
    /// The default ``init(inputDims:hiddenDims:numExperts:bias:)`` hardcodes SiLU with a
    /// compiled fused gate/up kernel; this overload trades that fusion for flexibility.
    public init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        activation: @escaping (MLXArray) -> MLXArray,
        activationProduct: (@Sendable (MLXArray, MLXArray) -> MLXArray)? = nil,
        bias: Bool = false
    ) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self.activation = activation
        self.activationProduct = activationProduct

        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)

        super.init()
    }

    /// Transform the expanded input ahead of the expert gather/sort.
    ///
    /// This pair of hooks exists so subclasses can wrap the expert
    /// projections without copying the legacy path's dataflow — and
    /// silently detaching from future changes to it, e.g. the gather/sort
    /// threshold or the compiled activation product. `RotateSwitchGLU`
    /// rotates activations here; the identity defaults add no graph nodes.
    /// Not yet wired into the SSD-streaming / stacked-buffer fast paths above —
    /// only the legacy fallback path below calls these.
    func transformInput(_ x: MLXArray) -> MLXArray { x }

    /// Transform the activated hidden state ahead of `downProj`.
    /// Identity by default — see `transformInput`.
    func transformHidden(_ x: MLXArray) -> MLXArray { x }

    /// Project and sort tokens through the three expert matmuls, returning the
    /// (still-sorted, still-unsqueezed) output alongside the inverse
    /// permutation needed to restore token order — the shared primitive both
    /// ``callAsFunction(_:_:)`` (unsort + squeeze) and ``callAndWeightedReduce``
    /// (fused weighted reduction, no unsort) build on.
    private func projectExperts(_ x: MLXArray, _ indices: MLXArray) -> (
        output: MLXArray, inverseOrder: MLXArray?
    ) {
        var x = MLX.expandedDimensions(x, axes: [-2, -3])
        x = transformInput(x)

        // We must force sorting/flattening when SSD streaming is active to properly batch
        // expert kernel dispatches dynamically over contiguous arrays.
        let isSSDStreaming = ExpertStreamingConfig.shared.isEnabled
        let doSort = sortsRoutes(indices.size) || isSSDStreaming

        var idx = indices
        var inverseOrder = MLXArray()

        if doSort {
            (x, idx, inverseOrder) = gatherSort(x: x, indices: indices)
        }

        // ── Cross-projection batched SSD streaming path ──────────────────
        // When all 3 projections are quantized and SSD-streaming is active,
        // orchestrate buffer allocation, pread, and compute across all 3
        // projections to minimize MLX.eval() calls:
        //   - Single-token (fast path): 1 eval merges idx + buffer alloc
        //   - Prompt (large batch): 2 evals (idx, then buffers)
        //   - NO final eval — next layer's eval(idx) forces this layer
        // This reduces from 4 evals/layer (original) to 1 eval/layer.
        if isSSDStreaming,
           let gateSSD = gateProj.resolveSSDInfo(),
           let upSSD = upProj.resolveSSDInfo(),
           let downSSD = downProj.resolveSSDInfo() {

            // ── EVAL REDUCTION STRATEGY ──────────────────────────────────────
            // For single-token generation (idx.size ≤ 32), we merge the sorted-
            // indices eval and buffer-allocation eval into ONE call, cutting from
            // 3 evals/layer to 1.  The final MLX.eval(x) is removed entirely:
            // the NEXT layer's SwitchGLU eval(idx) transitively forces this
            // layer's full output (including KV cache) through the lazy
            // dependency chain.  For the last layer, the generation loop's eval
            // of logits handles it.
            // ─────────────────────────────────────────────────────────────────

            if idx.size <= 32 {
                // ── FAST PATH: single-token generation with async I/O-GPU pipeline ──
                //
                // STRATEGY: Overlap NVMe I/O with GPU compute using asyncEval.
                //
                // Cold path (first token): Allocate persistent buffers, merged eval,
                //   full pread — same as ssd-opt-v1 baseline.
                //
                // Warm path (subsequent tokens): asyncEval(idx) starts GPU work
                //   (prev layer expert compute + current attention/router) while
                //   CPU speculatively preads predicted experts (from previous token's
                //   routing) into persistent buffers. After GPU sync, only ~30% of
                //   experts need on-demand pread (misses). Saves ~60ms/token by
                //   hiding I/O behind GPU compute.
                //
                // Memory cost: ~5GB for persistent buffers across 48 layers
                //   (vs ~13GB for the failed in-memory cache approach).

                // Buffers are sized on first use (usually top_k). A call that routes
                // more (e.g. an MTP verify step) must regrow them, or slot lookups
                // index past the end.
                let plan = persistentBufferPlan(
                    allocated: _persistentGate?.count, needed: idx.size)
                if plan.regrow {
                    _persistentGate = nil
                    _persistentUp = nil
                    _persistentDown = nil
                    _previousExpertIds = nil
                }
                let maxBuffers = plan.capacity

                if _persistentGate == nil {
                    // ── COLD PATH: first token, allocate persistent buffers ──
                    _persistentGate = gateProj.allocateExpertBuffers(maxBuffers)
                    _persistentUp = upProj.allocateExpertBuffers(maxBuffers)
                    _persistentDown = downProj.allocateExpertBuffers(maxBuffers)


                    // Merged eval: idx + buffer allocations (same as ssd-opt-v1)
                    var toEval: [MLXArray] = [idx]
                    toEval.append(contentsOf: _persistentGate!)
                    toEval.append(contentsOf: _persistentUp!)
                    toEval.append(contentsOf: _persistentDown!)
                    MLX.eval(toEval)

                    // Handle empty indices
                    if idx.size == 0 {
                        var outShape = x.shape
                        outShape[outShape.count - 1] = downProj.outputDims
                        let result = MLXArray.zeros(outShape).asType(.float16)
                        if doSort {
                            return (result, inverseOrder)
                        }
                        return (result, nil)
                    }

                    // Parse routing
                    let cpuIndices = idx.asArray(UInt32.self)
                    var ranges = [ExpertRange]()
                    var startIdx = 0
                    while startIdx < cpuIndices.count {
                        let eid = Int(cpuIndices[startIdx])
                        var endIdx = startIdx + 1
                        while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
                        ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
                        startIdx = endIdx
                    }

                    // Full concurrent pread (baseline path)
                    let totalReads = ranges.count * 3
                    let errState = ThreadSafeError()
                    DispatchQueue.concurrentPerform(iterations: totalReads) { [ranges] i in
                        errState.catchError {
                        let expertIdx = i / 3
                        let projIdx = i % 3
                        let r = ranges[expertIdx]
                        switch projIdx {
                        case 0:
                            let ssd = self.gateProj.resolveSSDInfo(expertIndex: r.id) ?? (gateSSD.path, gateSSD.tensorName, UInt32(r.id))
                            MLXFast.preadInto(self._persistentGate![expertIdx], safetensorsPath: ssd.path,
                                              tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                        case 1:
                            let ssd = self.upProj.resolveSSDInfo(expertIndex: r.id) ?? (upSSD.path, upSSD.tensorName, UInt32(r.id))
                            MLXFast.preadInto(self._persistentUp![expertIdx], safetensorsPath: ssd.path,
                                              tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                        default:
                            let ssd = self.downProj.resolveSSDInfo(expertIndex: r.id) ?? (downSSD.path, downSSD.tensorName, UInt32(r.id))
                            MLXFast.preadInto(self._persistentDown![expertIdx], safetensorsPath: ssd.path,
                                              tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                        }
                        }
                    }
                    errState.check()

                    // Store routing for next token's predictions
                    _previousExpertIds = ranges.map { $0.id }

                    // Lazy compute
                    let usedGate = Array(_persistentGate![0..<ranges.count])
                    let usedUp = Array(_persistentUp![0..<ranges.count])
                    let usedDown = Array(_persistentDown![0..<ranges.count])
                    let xGate = gateProj.computeExperts(x, buffers: usedGate, ranges: ranges)
                    let xUp = upProj.computeExperts(x, buffers: usedUp, ranges: ranges)
                    let intermediate = activated(xGate, xUp)
                    x = downProj.computeExperts(intermediate, buffers: usedDown, ranges: ranges)

                } else {
                    // ── WARM PATH: asyncEval + speculative pread pipeline ──

                    // Start GPU work asynchronously: forces prev layer's expert
                    // compute + current layer's attention + router.
                    // GPU time: ~2.7ms. CPU is free immediately.
                    asyncEval(idx)

                    // Speculative pread during GPU async window.
                    // Load previous token's experts into persistent buffers.
                    // ~70% will match this token's routing (expert stickiness).
                    // The 1.7ms of pread overlaps with 2.7ms of GPU work.
                    if let prevIds = _previousExpertIds {
                        let specCount = min(prevIds.count, maxBuffers)
                        let specReads = specCount * 3
                        let errState = ThreadSafeError()
                        DispatchQueue.concurrentPerform(iterations: specReads) { i in
                            errState.catchError {
                            let slot = i / 3
                            let proj = i % 3
                            let expertId = prevIds[slot]
                            switch proj {
                            case 0:
                                let ssd = self.gateProj.resolveSSDInfo(expertIndex: expertId) ?? (gateSSD.path, gateSSD.tensorName, UInt32(expertId))
                                MLXFast.preadInto(self._persistentGate![slot], safetensorsPath: ssd.path,
                                                  tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                            case 1:
                                let ssd = self.upProj.resolveSSDInfo(expertIndex: expertId) ?? (upSSD.path, upSSD.tensorName, UInt32(expertId))
                                MLXFast.preadInto(self._persistentUp![slot], safetensorsPath: ssd.path,
                                                  tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                            default:
                                let ssd = self.downProj.resolveSSDInfo(expertIndex: expertId) ?? (downSSD.path, downSSD.tensorName, UInt32(expertId))
                                MLXFast.preadInto(self._persistentDown![slot], safetensorsPath: ssd.path,
                                                  tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                            }
                            }
                        }
                        errState.check()
                    }

                    // Sync on idx (blocks until GPU finishes attention + router)
                    if idx.size == 0 {
                        var outShape = x.shape
                        outShape[outShape.count - 1] = downProj.outputDims
                        let result = MLXArray.zeros(outShape).asType(.float16)
                        if doSort {
                            return (result, inverseOrder)
                        }
                        return (result, nil)
                    }

                    // Parse actual routing
                    let cpuIndices = idx.asArray(UInt32.self)
                    var ranges = [ExpertRange]()
                    var startIdx = 0
                    while startIdx < cpuIndices.count {
                        let eid = Int(cpuIndices[startIdx])
                        var endIdx = startIdx + 1
                        while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
                        ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
                        startIdx = endIdx
                    }
                    let actualIds = ranges.map { $0.id }

                    // Map actual experts to persistent buffer slots.
                    // Hits: buffer slot already has correct data from speculative pread.
                    // Misses: assign to a free slot, pread on demand.
                    var usedGate = [MLXArray]()
                    var usedUp = [MLXArray]()
                    var usedDown = [MLXArray]()

                    if let prevIds = _previousExpertIds {
                        var prevSlotMap = [Int: Int]()  // expertId -> buffer slot
                        for (slot, eid) in prevIds.enumerated() {
                            prevSlotMap[eid] = slot
                        }

                        var usedSlots = Set<Int>()
                        var missInfo = [(rangeIdx: Int, expertId: Int, bufferSlot: Int)]()
                        var slotExhausted = false

                        for (ri, r) in ranges.enumerated() {
                            if let slot = prevSlotMap[r.id], !usedSlots.contains(slot) {
                                // HIT: persistent buffer[slot] has correct expert data
                                usedGate.append(_persistentGate![slot])
                                usedUp.append(_persistentUp![slot])
                                usedDown.append(_persistentDown![slot])
                                usedSlots.insert(slot)
                            } else {
                                // MISS: find a free slot
                                guard let freeSlot = (0..<maxBuffers).first(where: { !usedSlots.contains($0) }) else {
                                    // All buffer slots exhausted — fall through to
                                    // full-pread path below (Issue #87)
                                    slotExhausted = true
                                    break
                                }
                                usedGate.append(_persistentGate![freeSlot])
                                usedUp.append(_persistentUp![freeSlot])
                                usedDown.append(_persistentDown![freeSlot])
                                usedSlots.insert(freeSlot)
                                missInfo.append((ri, r.id, freeSlot))
                            }
                        }

                        // Pread only misses (~30% of experts, ~6 reads at QD=6)
                        if !slotExhausted && !missInfo.isEmpty {
                            let totalMissReads = missInfo.count * 3
                            let errState = ThreadSafeError()
                            DispatchQueue.concurrentPerform(iterations: totalMissReads) { [missInfo] i in
                                errState.catchError {
                                let mIdx = i / 3
                                let proj = i % 3
                                let info = missInfo[mIdx]
                                switch proj {
                                case 0:
                                    let ssd = self.gateProj.resolveSSDInfo(expertIndex: info.expertId) ?? (gateSSD.path, gateSSD.tensorName, UInt32(info.expertId))
                                    MLXFast.preadInto(self._persistentGate![info.bufferSlot],
                                                      safetensorsPath: ssd.path,
                                                      tensorName: ssd.tensorName,
                                                      expertIndex: ssd.readIndex)
                                case 1:
                                    let ssd = self.upProj.resolveSSDInfo(expertIndex: info.expertId) ?? (upSSD.path, upSSD.tensorName, UInt32(info.expertId))
                                    MLXFast.preadInto(self._persistentUp![info.bufferSlot],
                                                      safetensorsPath: ssd.path,
                                                      tensorName: ssd.tensorName,
                                                      expertIndex: ssd.readIndex)
                                default:
                                    let ssd = self.downProj.resolveSSDInfo(expertIndex: info.expertId) ?? (downSSD.path, downSSD.tensorName, UInt32(info.expertId))
                                    MLXFast.preadInto(self._persistentDown![info.bufferSlot],
                                                      safetensorsPath: ssd.path,
                                                      tensorName: ssd.tensorName,
                                                      expertIndex: ssd.readIndex)
                                }
                                }
                            }
                            errState.check()
                        }
                    }

                    // Slot exhaustion or no predictions — full pread fallback
                    if usedGate.count != ranges.count {
                        usedGate.removeAll()
                        usedUp.removeAll()
                        usedDown.removeAll()
                        for i in 0..<ranges.count {
                            usedGate.append(_persistentGate![i])
                            usedUp.append(_persistentUp![i])
                            usedDown.append(_persistentDown![i])
                        }
                        let totalReads = ranges.count * 3
                        let errState = ThreadSafeError()
                        DispatchQueue.concurrentPerform(iterations: totalReads) { [ranges] i in
                            errState.catchError {
                            let expertIdx = i / 3
                            let projIdx = i % 3
                            let r = ranges[expertIdx]
                            switch projIdx {
                            case 0:
                                let ssd = self.gateProj.resolveSSDInfo(expertIndex: r.id) ?? (gateSSD.path, gateSSD.tensorName, UInt32(r.id))
                                MLXFast.preadInto(self._persistentGate![expertIdx], safetensorsPath: ssd.path,
                                                  tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                            case 1:
                                let ssd = self.upProj.resolveSSDInfo(expertIndex: r.id) ?? (upSSD.path, upSSD.tensorName, UInt32(r.id))
                                MLXFast.preadInto(self._persistentUp![expertIdx], safetensorsPath: ssd.path,
                                                  tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                            default:
                                let ssd = self.downProj.resolveSSDInfo(expertIndex: r.id) ?? (downSSD.path, downSSD.tensorName, UInt32(r.id))
                                MLXFast.preadInto(self._persistentDown![expertIdx], safetensorsPath: ssd.path,
                                                  tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                            }
                            }
                        }
                        errState.check()
                    }

                    // Update routing for next token's predictions
                    _previousExpertIds = actualIds

                    // Lazy compute (no eval — next layer forces it)
                    let xGate = gateProj.computeExperts(x, buffers: usedGate, ranges: ranges)
                    let xUp = upProj.computeExperts(x, buffers: usedUp, ranges: ranges)
                    let intermediate = activated(xGate, xUp)
                    x = downProj.computeExperts(intermediate, buffers: usedDown, ranges: ranges)
                }

            } else {
                // ── PROMPT PATH: larger batches ──
                // Eval indices first (needed for range count), then allocate exact buffers.
                MLX.eval(idx)

                // Handle empty indices
                if idx.size == 0 {
                    var outShape = x.shape
                    outShape[outShape.count - 1] = downProj.outputDims
                    let result = MLXArray.zeros(outShape).asType(.float16)
                    if doSort {
                        return (result, inverseOrder)
                    }
                    return (result, nil)
                }

                // Parse expert ranges
                let cpuIndices = idx.asArray(UInt32.self)
                var ranges = [ExpertRange]()
                var startIdx = 0
                while startIdx < cpuIndices.count {
                    let eid = Int(cpuIndices[startIdx])
                    var endIdx = startIdx + 1
                    while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
                    ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
                    startIdx = endIdx
                }

                // Allocate exact buffer count and eval
                let gateBuffers = gateProj.allocateExpertBuffers(ranges.count)
                let upBuffers = upProj.allocateExpertBuffers(ranges.count)
                let downBuffers = downProj.allocateExpertBuffers(ranges.count)
                MLX.eval(gateBuffers + upBuffers + downBuffers)

                // Concurrent pread (same as fast path)
                let totalReads = ranges.count * 3
                let errState = ThreadSafeError()
                DispatchQueue.concurrentPerform(iterations: totalReads) { [ranges] i in
                    errState.catchError {
                    let expertIdx = i / 3
                    let projIdx = i % 3
                    let r = ranges[expertIdx]
                    switch projIdx {
                    case 0:
                        let ssd = self.gateProj.resolveSSDInfo(expertIndex: r.id) ?? (gateSSD.path, gateSSD.tensorName, UInt32(r.id))
                        MLXFast.preadInto(gateBuffers[expertIdx], safetensorsPath: ssd.path,
                                          tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                    case 1:
                        let ssd = self.upProj.resolveSSDInfo(expertIndex: r.id) ?? (upSSD.path, upSSD.tensorName, UInt32(r.id))
                        MLXFast.preadInto(upBuffers[expertIdx], safetensorsPath: ssd.path,
                                          tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                    default:
                        let ssd = self.downProj.resolveSSDInfo(expertIndex: r.id) ?? (downSSD.path, downSSD.tensorName, UInt32(r.id))
                        MLXFast.preadInto(downBuffers[expertIdx], safetensorsPath: ssd.path,
                                          tensorName: ssd.tensorName, expertIndex: ssd.readIndex)
                    }
                    }
                }
                errState.check()

                // Lazy compute (no eval — next layer forces it)
                let xGate = gateProj.computeExperts(x, buffers: gateBuffers, ranges: ranges)
                let xUp = upProj.computeExperts(x, buffers: upBuffers, ranges: ranges)
                let intermediate = activated(xGate, xUp)
                x = downProj.computeExperts(intermediate, buffers: downBuffers, ranges: ranges)
            }

            // Callers unsort with `inverseOrder`; unsorting here too scrambled the rows.
            return (x, doSort ? inverseOrder : nil)
        }

        // ── Fallback: original sequential path (non-SSD or non-quantized) ──
        let xUp = upProj(x, idx, sortedIndices: doSort)
        let xGate = gateProj(x, idx, sortedIndices: doSort)
        var hidden = activated(xGate, xUp)
        hidden = transformHidden(hidden)
        x = downProj(
            hidden,
            idx,
            sortedIndices: doSort)

        return (x, doSort ? inverseOrder : nil)
    }

    private func legacyWeightedReduction(
        _ projected: (output: MLXArray, inverseOrder: MLXArray?),
        indices: MLXArray,
        weights: MLXArray
    ) -> MLXArray {
        var output = projected.output
        if let inverseOrder = projected.inverseOrder {
            output = scatterUnsort(x: output, invOrder: inverseOrder, shape: indices.shape)
        }
        return weightedExpertSum(MLX.squeezed(output, axis: -2), weights)
    }

    /// Whether this call has the exact frozen, quantized inference topology
    /// supported by ``weightedExpertUnsort``.
    package func supportsDirectWeightedReduction(
        _ x: MLXArray, _ indices: MLXArray, weights: MLXArray
    ) -> Bool {
        let projections = [gateProj, upProj, downProj]
        return Device.defaultDevice().deviceType == .gpu
            && inputDims.isMultiple(of: 64)
            && x.ndim == 2
            && x.dim(1) == inputDims
            && x.dtype == .bfloat16
            && indices.ndim == 2
            && indices.dim(0) == x.dim(0)
            && indices.dim(1) == 8
            && indices.dtype == .uint32
            && weights.shape == indices.shape
            && weights.dtype == .bfloat16
            && indices.size >= 64
            && projections.allSatisfy {
                ObjectIdentifier(type(of: $0)) == ObjectIdentifier(QuantizedSwitchLinear.self)
                    && $0.bias == nil
            }
            && trainableParameters().flattened().isEmpty
    }

    /// The fewest routes this layer sorts by expert, or `nil` for the library's crossover.
    package var minimumSortedRoutes: Int?

    /// Whether this layer sorts `routeCount` routes by expert before projecting them.
    package func sortsRoutes(_ routeCount: Int) -> Bool {
        if let minimumSortedRoutes { return routeCount >= minimumSortedRoutes }
        return shouldSortExpertRoutes(
            routeCount: routeCount, quantized: upProj is QuantizedSwitchLinear)
    }

    /// The expert outputs in route-sorted order `[routes, 1, outputDims]` and the inverse order
    /// that ``callAsFunction(_:_:)`` unsorts them with, or `nil` when it does not sort.
    package func sortedExpertOutputs(_ x: MLXArray, _ indices: MLXArray) -> (
        output: MLXArray, inverseOrder: MLXArray
    )? {
        let projected = projectExperts(x, indices)
        guard let inverseOrder = projected.inverseOrder else { return nil }
        return (projected.output, inverseOrder)
    }

    /// Project and combine selected experts, directly reducing sorted
    /// production prefill rows when requested and eligible.
    ///
    /// Disabled, decode-sized, non-bfloat16, custom, and trainable calls use
    /// the established scatter + ``weightedExpertSum`` path unchanged.
    package func callAndWeightedReduce(
        _ x: MLXArray,
        _ indices: MLXArray,
        weights: MLXArray,
        fuseSortedReduction: Bool
    ) -> MLXArray {
        guard fuseSortedReduction,
            supportsDirectWeightedReduction(x, indices, weights: weights)
        else {
            return weightedExpertSum(callAsFunction(x, indices), weights)
        }

        let projected = projectExperts(x, indices)
        guard let inverseOrder = projected.inverseOrder,
            projected.output.ndim == 3,
            projected.output.dim(-2) == 1,
            projected.output.dim(-1) == inputDims,
            projected.output.dtype == .bfloat16
        else {
            return legacyWeightedReduction(projected, indices: indices, weights: weights)
        }

        return weightedExpertUnsort(
            sortedOutputs: MLX.squeezed(projected.output, axis: -2),
            inverseOrder: inverseOrder,
            weights: weights)
    }
}

// MARK: - FusedGateUpSwitchGLU

/// SwitchGLU variant for models that ship a single fused `gate_up_proj` weight
/// of shape `[numExperts, 2*hiddenDims, inputDims]` instead of separate
/// `gate_proj` / `up_proj`. Used by Gemma 4 26B MoE.
open class FusedGateUpSwitchGLU: Module {
    @ModuleInfo(key: "gate_up_proj") var gateUpProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    let inputDims: Int
    let hiddenDims: Int
    let numExperts: Int
    let activation: (MLXArray) -> MLXArray
    let activationProduct: (@Sendable (MLXArray, MLXArray) -> MLXArray)?

    public init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        bias: Bool = false
    ) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self.activation = MLXNN.silu
        self.activationProduct = compiledSiluProduct

        self._gateUpProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: 2 * hiddenDims, numExperts: numExperts, bias: bias)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)

        super.init()
    }

    public init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        activation: @escaping (MLXArray) -> MLXArray,
        activationProduct: (@Sendable (MLXArray, MLXArray) -> MLXArray)? = nil,
        bias: Bool = false
    ) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self.activation = activation
        self.activationProduct = activationProduct

        self._gateUpProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: 2 * hiddenDims, numExperts: numExperts, bias: bias)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)

        super.init()
    }

    open func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var x = MLX.expandedDimensions(x, axes: [-2, -3])

        let doSort = shouldSortExpertRoutes(
            routeCount: indices.size,
            quantized: gateUpProj is QuantizedSwitchLinear)

        var idx = indices
        var inverseOrder = MLXArray()

        if doSort {
            (x, idx, inverseOrder) = gatherSort(x: x, indices: indices)
        }

        let gateUp = gateUpProj(x, idx, sortedIndices: doSort)
        let parts = MLX.split(gateUp, parts: 2, axis: -1)
        let activated =
            if let activationProduct {
                activationProduct(parts[0], parts[1])
            } else {
                activation(parts[0]) * parts[1]
            }
        x = downProj(
            activated,
            idx,
            sortedIndices: doSort)

        if doSort {
            x = scatterUnsort(x: x, invOrder: inverseOrder, shape: indices.shape)
        }

        return MLX.squeezed(x, axis: -2)
    }
}

// MARK: - SwitchLinear

open class SwitchLinear: Module, Quantizable {
    @ModuleInfo(key: "weight") public var weight: MLXArray
    @ModuleInfo(key: "bias") public var bias: MLXArray?
    public var weightScaleInv: MLXArray?

    // SSD streaming map for unstacked experts: expertId -> (path, tensorName)
    public var unstackedSSDMap: [Int: (path: String, tensorName: String)]?
    public var tensorName: String?

    public let inputDims: Int
    public let outputDims: Int
    public let numExperts: Int

    public func resolveSSDInfo() -> (path: String, tensorName: String)? {
        #if os(macOS)
        guard ExpertStreamingConfig.shared.useDirectNVMe else { return nil }
        if let map = unstackedSSDMap, let first = map[0] {
            return (first.path, first.tensorName)
        }
        guard let tName = self.tensorName,
              let filename = ExpertStreamerManager.shared?.getFile(for: tName),
              let dir = ExpertStreamingConfig.shared.modelDirectory else { return nil }
        let path = dir.appendingPathComponent(filename).path
        return (path, tName)
        #else
        return nil
        #endif
    }

    public func resolveSSDInfo(expertIndex: Int) -> (path: String, tensorName: String, readIndex: UInt32)? {
        #if os(macOS)
        guard ExpertStreamingConfig.shared.useDirectNVMe else { return nil }
        if let unstacked = self.unstackedSSDMap?[expertIndex] {
            return (unstacked.path, unstacked.tensorName, 0)
        }
        guard let base = resolveSSDInfo() else { return nil }
        return (base.path, base.tensorName, UInt32(expertIndex))
        #else
        return nil
        #endif
    }

    public init(inputDims: Int, outputDims: Int, numExperts: Int, bias: Bool = true) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts

        self._weight.wrappedValue = MLXArray.zeros([numExperts, outputDims, inputDims], type: Float16.self)

        if bias {
            self._bias.wrappedValue = MLXArray.zeros([numExperts, outputDims])
        }

        // weightScaleInv is a plain var (not @ModuleInfo), populated dynamically.
        // Expert weights are pre-dequanted in sanitize; no loader population needed.

        super.init()
    }

    /// Initializer meant for subclasses to provide weight and bias arrays directly.
    ///
    /// This is used e.g. by ``QuantizedSwitchLinear`` to provide quantized weights and biases
    /// rather than have ``SwitchLinear`` compute them.
    public init(
        inputDims: Int, outputDims: Int, numExperts: Int,
        weight: MLXArray, bias: MLXArray? = nil
    ) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts

        self._weight.wrappedValue = weight
        self._bias.wrappedValue = bias
    }

    private lazy var fp8GatherGemvKernel = {
        let metalSource = """
            uint base_row = threadgroup_position_in_grid.x * ROWS_PER_TG;
            uint token_idx = threadgroup_position_in_grid.y;
            uint ti_idx = thread_position_in_threadgroup.x;
            uint tg_size = threads_per_threadgroup.x;
            
            int expert_idx = indices[token_idx];
            if (expert_idx < 0 || expert_idx >= NUM_EXPERTS) {
                if (ti_idx == 0) {
                    for (uint r = 0; r < ROWS_PER_TG; r++) {
                        uint row = base_row + r;
                        if (row < OUT_DIM) out[token_idx * OUT_DIM + row] = (bfloat)0.0f;
                    }
                }
                return;
            }
            
            int scale_cols = (IN_DIM + BS - 1) / BS;
            int scale_expert_offset = expert_idx * ((OUT_DIM + BS - 1)/BS) * scale_cols;
            int w_expert_offset = expert_idx * OUT_DIM * IN_DIM;
            
            device const uint8_t *w_expert = (device const uint8_t *)w + w_expert_offset;
            device const bfloat *scales_expert = (device const bfloat *)scales + scale_expert_offset;
            device const bfloat *x_token = (device const bfloat *)x + token_idx * IN_DIM;
            
            for (uint r = 0; r < ROWS_PER_TG; r++) {
                uint row = base_row + r;
                if (row >= OUT_DIM) continue;
                
                float sum = 0.0f;
                for (int col = ti_idx; col < IN_DIM; col += tg_size) {
                    int scale_idx = (row / BS) * scale_cols + (col / BS);
                    float scale_val = (float)scales_expert[scale_idx];
                    
                    uint8_t w_byte = w_expert[row * IN_DIM + col];
                    
                    float w_val = 0.0f;
                    if (w_byte != 0 && w_byte != 0x80) {
                        uint s = (w_byte >> 7) & 1;
                        uint e = (w_byte >> 3) & 0xF;
                        uint m = w_byte & 0x7;
                        float sign = s ? -1.0f : 1.0f;
                        if (e == 0) {
                            w_val = sign * exp2(-6.0f) * (m / 8.0f);
                        } else if (!(e == 15 && m == 7)) {
                            w_val = sign * exp2(float(e) - 7.0f) * (1.0f + m / 8.0f);
                        }
                    }
                    
                    w_val *= scale_val;
                    float x_val = (float)x_token[col];
                    
                    sum += w_val * x_val;
                }
                
                threadgroup float shared_sum[1024];
                shared_sum[ti_idx] = sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                
                for (uint stride = tg_size / 2; stride > 0; stride /= 2) {
                    if (ti_idx < stride) {
                        shared_sum[ti_idx] += shared_sum[ti_idx + stride];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                
                if (ti_idx == 0) {
                    out[token_idx * OUT_DIM + row] = (bfloat)shared_sum[0];
                }
            }
        """
        return { (rowsPerTg: Int) in
            let actualSource = """
            #define IN_DIM \(self.inputDims)
            #define OUT_DIM \(self.outputDims)
            #define NUM_EXPERTS \(self.numExperts)
            #define BS 128
            #define ROWS_PER_TG \(rowsPerTg)
            
            \(metalSource)
            """
            return MLXFast.metalKernel(
                name: "fp8_gather_gemv",
                inputNames: ["x", "w", "scales", "indices"],
                outputNames: ["out"],
                source: actualSource
            )
        }
    }()

    open func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        let w = self.weight
        var result: MLXArray
        
        if let inv = self.weightScaleInv, inv.size > 0 {
            var numTokens = x.size / inputDims
            if numTokens == 0 {
                var outShape = x.shape
                outShape[outShape.count - 1] = outputDims
                return MLXArray.zeros(outShape).asType(x.dtype)
            }
            
            var x = x
            let expectedXShape = Array(indices.shape) + [inputDims]
            
            // If x doesn't match the expected broadcasting shape for indices, broadcast it
            // gatherMM natively broadcasts, but our fp8GatherGemvKernel does not.
            if x.shape != expectedXShape && x.size < indices.size * inputDims {
                var xToBroadcast = x
                if x.ndim == 5 {
                    // x is [B, S, 1, 1, D], we need [B, S, 1, D] to broadcast to [B, S, topK, D]
                    xToBroadcast = x.reshaped([x.dim(0), x.dim(1), 1, inputDims])
                }
                x = MLX.broadcast(xToBroadcast, to: expectedXShape)
            }
            
            numTokens = x.size / inputDims
            
            let xFlat = x.reshaped([numTokens, inputDims]).contiguous()
            let indicesFlat = indices.reshaped([numTokens]).contiguous()
            
            let outShape = [numTokens, outputDims]
            let safeInv = inv.asType(.bfloat16).contiguous()
            let wContig = w.contiguous()
            
            let isBatch = numTokens >= 64
            let rowsPerTg = isBatch ? 16 : 1
            let outDimGrid = (outputDims + rowsPerTg - 1) / rowsPerTg
            
            result = fp8GatherGemvKernel(rowsPerTg)(
                [xFlat, wContig, safeInv, indicesFlat],
                grid: (outDimGrid * 256, numTokens, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [outShape],
                outputDTypes: [x.dtype]
            )[0]
            result = result.reshaped(Array(x.shape.dropLast()) + [outputDims])
        } else {
            let weightT = w.swappedAxes(-1, -2)
            result = MLX.gatherMM(x, weightT, rhsIndices: indices, sortedIndices: sortedIndices)
        }

        if let bias = self.bias {
            result = result + MLX.expandedDimensions(bias[indices], axis: -2)
        }

        return result
    }

    // MARK: - Cross-projection batching helpers (SSD streaming)

    /// Allocate zero-filled weight buffers for `count` experts (lazy, not yet eval'd).
    public func allocateExpertBuffers(_ count: Int) -> [MLXArray] {
        var buffers = [MLXArray]()
        for _ in 0..<count {
            buffers.append(MLXArray.zeros([1, self.outputDims, self.inputDims]).asType(self.weight.dtype))
        }
        return buffers
    }

    public func computeExperts(_ x: MLXArray, buffers: [MLXArray], ranges: [ExpertRange]) -> MLXArray {
        var expertResults = [MLXArray]()
        for (i, r) in ranges.enumerated() {
            let rangeX = x[r.start ..< r.end]
            let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
            
            var w = buffers[i]
            // DUMMY DEPENDENCY: Prevent MLX from caching fromFp8.
            // Since `buffers[i]` is mutated via C++ memcpy (preadInto), MLX doesn't know it changed.
            // We use a random value that evaluates to 0 (uint8) to force a new graph node.
            let dummy = MLXRandom.uniform(low: 0.0, high: 0.1).asType(.uint8)
            w = w + dummy

            if let inv = self.weightScaleInv, inv.size > 0 {
                // Swift MLX safetensors loader maps F8_E4M3 → uint8 (raw bit patterns).
                // We must call MLXFast.fromFp8 explicitly to get the same signed float values.
                let wFp = MLXFast.fromFp8(w, dtype: .bfloat16)
                // w is [1, outDim, inDim] (one expert loaded from SSD)
                let bs = 128
                let (m, n) = (wFp.dim(1), wFp.dim(2))
                let outBlocks = (m + bs - 1) / bs
                let inBlocks  = (n + bs - 1) / bs
                let padBottom = (bs - m % bs) % bs
                let padSide   = (bs - n % bs) % bs
                if i == 0 {

                }
                var padded = MLX.padded(wFp, widths: [IntOrPair((0, 0)), IntOrPair((0, padBottom)), IntOrPair((0, padSide))])
                if i == 0 {

                }
                padded = padded.reshaped([1, outBlocks, bs, inBlocks, bs])

                // inv may be:
                //  - 3D stacked: [numExperts, outBlocks, inBlocks]  (memory-resident path)
                //  - 2D per-expert: [outBlocks, inBlocks]           (if loaded directly)
                let invSlice: MLXArray
                if inv.ndim == 3 {
                    // Stacked: pick this expert's row and unsqueeze batch dim
                    invSlice = inv[r.id ..< r.id + 1]  // [1, outBlocks, inBlocks]
                    if i == 0 {

                    }
                } else {
                    // Already 2D — unsqueeze for batch broadcast
                    invSlice = MLX.expandedDimensions(inv, axis: 0)  // [1, outBlocks, inBlocks]
                    if i == 0 {

                    }
                }

                let scaled = padded * invSlice[0..., 0..., .newAxis, 0..., .newAxis]
                let dequantized = scaled.reshaped([1, m + padBottom, n + padSide])[0..., 0 ..< m, 0 ..< n]
                w = dequantized.asType(x.dtype)
            } else {
                if i == 0 { print("[SwitchLayers] computeExperts: NO weightScaleInv found! w shape=\(w.shape), dtype=\(w.dtype)") }
            }

            var expertOutput = MLX.gatherMM(
                rangeX, w.swappedAxes(-1, -2),
                rhsIndices: expertIndices,
                sortedIndices: true
            )
            if let bias = self.bias {
                let biasSlice = bias[r.id ..< r.id + 1]
                expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
            }
            let leadingShape = Array(rangeX.shape.dropLast())
            let canonicalShape = leadingShape + [self.outputDims]
            if expertOutput.shape != canonicalShape {
                expertOutput = expertOutput.reshaped(canonicalShape)
            }
            expertResults.append(expertOutput)
        }
        return MLX.concatenated(expertResults, axis: 0)
    }

    public func computeExpertsFused(
        _ x: MLXArray, stackedBuffer: MLXArray, slotPerToken: MLXArray, slotExperts: [Int32]
    ) -> MLXArray {
        // Fallback for unquantized/FP8 - emulate the fused gather by evaluating active slots sequentially
        let slots = slotPerToken.asArray(Int32.self)
        if slots.isEmpty {
            return MLXArray.zeros(x.shape).asType(x.dtype)
        }
        
        var currentSlot = slots.first ?? 0
        var currentStart = 0
        var ranges = [(slot: Int32, start: Int, end: Int)]()
        for (i, slot) in slots.enumerated() {
            if slot != currentSlot {
                ranges.append((slot: currentSlot, start: currentStart, end: i))
                currentSlot = slot
                currentStart = i
            }
        }
        ranges.append((slot: currentSlot, start: currentStart, end: slots.count))

        var expertResults = [MLXArray]()
        for r in ranges {
            let expertId = Int(slotExperts[Int(r.slot)])
            let rangeX = x[r.start ..< r.end]
            let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
            
            var w = stackedBuffer[Int(r.slot)][.newAxis, 0..., 0...] // [1, outDim, inDim]
            
            // CACHE BREAKER: Invalidate MLX graph cache for this buffer slot.
            // Since we mutate the underlying memory via pread (C++), we must change the ID.
            let dummy = MLXRandom.uniform(low: 0.0, high: 0.001)
            w = MLX.depends(input: w, dependencies: [dummy])
            
            if let inv = self.weightScaleInv, inv.size > 0 {
                let wFp = MLXFast.fromFp8(w, dtype: .bfloat16)
                
                MLX.eval(wFp)
                
                let bs = 128
                let (m, n) = (wFp.dim(1), wFp.dim(2))
                let padBottom = (bs - m % bs) % bs
                let padSide   = (bs - n % bs) % bs
                var padded = MLX.padded(wFp, widths: [IntOrPair((0, 0)), IntOrPair((0, padBottom)), IntOrPair((0, padSide))])
                padded = padded.reshaped([wFp.dim(0), (m + padBottom) / bs, bs, (n + padSide) / bs, bs])
                let invSlice = inv[expertId ..< expertId + 1]
                let scaled = padded * invSlice[0..., 0..., .newAxis, 0..., .newAxis]
                let dequantized = scaled.reshaped([wFp.dim(0), m + padBottom, n + padSide])[0..., 0 ..< m, 0 ..< n]
                w = dequantized.asType(x.dtype)
            } else {
                print("[SwitchLayers] computeExpertsFused: FATAL ERROR: NO weightScaleInv found! w shape=\(w.shape), dtype=\(w.dtype)")
                fflush(stdout)
            }
            
            var expertOutput = MLX.gatherMM(
                rangeX, w.swappedAxes(-1, -2),
                rhsIndices: expertIndices,
                sortedIndices: true
            )
            
            if let bias = self.bias {
                let biasSlice = bias[expertId ..< expertId + 1]
                expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
            }
            
            let leadingShape = Array(rangeX.shape.dropLast())
            let canonicalShape = leadingShape + [self.outputDims]
            if expertOutput.shape != canonicalShape {
                expertOutput = expertOutput.reshaped(canonicalShape)
            }
            expertResults.append(expertOutput)
        }
        
        return MLX.concatenated(expertResults, axis: 0)
    }

    public func toQuantized(groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode) -> Module {
        QuantizedSwitchLinear(self, groupSize: groupSize, bits: bits, mode: mode)
    }
}

open class QuantizedSwitchLinear: SwitchLinear, Quantized {
    @ModuleInfo(key: "scales") var scales: MLXArray
    @ModuleInfo(key: "biases") var biases: MLXArray?

    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode
    public init(
        _ other: SwitchLinear, groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode = .affine
    ) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode

        let (quantizedWeight, scales, biases) = MLX.quantized(
            other.weight, groupSize: groupSize, bits: bits, mode: mode)

        self._scales.wrappedValue = scales
        self._biases.wrappedValue = biases

        super.init(
            inputDims: other.inputDims, outputDims: other.outputDims, numExperts: other.numExperts,
            weight: quantizedWeight, bias: other.bias)

        self.freeze()
    }

    override open func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        if ExpertStreamingConfig.shared.isEnabled {
            MLX.eval(indices)
            if indices.size == 0 {
                var outShape = x.shape
                outShape[outShape.count - 1] = self.outputDims
                return MLXArray.zeros(outShape).asType(.float16)
            }

            let cpuIndices = indices.asArray(UInt32.self)
            var expertResults = [MLXArray]()
            var startIdx = 0

            // macOS directNVMe: resolve the safetensors shard + tensor offset once.
            // iOS mmapPageCache: ssdInfo = nil → falls through to mmap prefault below.
            let ssdInfo: (path: String, tensorName: String)? = {
                #if os(macOS)
                guard ExpertStreamingConfig.shared.useDirectNVMe,
                      let tName = self.tensorName,
                      let filename = ExpertStreamerManager.shared?.getFile(for: tName),
                      let dir = ExpertStreamingConfig.shared.modelDirectory else { return nil }
                let path = dir.appendingPathComponent(filename).path
                return (path, tName)
                #else
                return nil  // iOS always uses mmap fallback
                #endif
            }()

            // ---- Parse expert ranges ----
            var ranges = [ExpertRange]()
            while startIdx < cpuIndices.count {
                let eid = Int(cpuIndices[startIdx])
                var endIdx = startIdx + 1
                while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
                ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
                startIdx = endIdx
            }

            if let info = ssdInfo {
                // ---- Batch-allocate weight buffers (1 eval for all) ----
                var buffers = [MLXArray]()
                for _ in ranges {
                    buffers.append(MLXArray.zeros([1, self.weight.dim(1), self.weight.dim(2)]).asType(self.weight.dtype))
                }
                MLX.eval(buffers)

                // ---- Sequential pread into each fresh buffer ----
                for (i, r) in ranges.enumerated() {
                    let ssd = self.resolveSSDInfo(expertIndex: r.id) ?? (info.path, info.tensorName, UInt32(r.id))
                    MLXFast.preadInto(
                        buffers[i],
                        safetensorsPath: ssd.path,
                        tensorName: ssd.tensorName,
                        expertIndex: ssd.readIndex
                    )
                }

                // ---- GPU compute for all experts ----
                for (i, r) in ranges.enumerated() {
                    let rangeX = x[r.start ..< r.end]
                    let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
                    let expertScales = self.scales[r.id ..< r.id + 1]
                    var expertBiases: MLXArray? = nil
                    if let b = self.biases { expertBiases = b[r.id ..< r.id + 1] }

                    var expertOutput = MLX.gatherQuantizedMM(
                        rangeX, buffers[i],
                        scales: expertScales, biases: expertBiases,
                        rhsIndices: expertIndices, transpose: true,
                        groupSize: self.groupSize, bits: self.bits, mode: mode, sortedIndices: true
                    )
                    if let bias = self.bias {
                        let biasSlice = bias[r.id ..< r.id + 1]
                        expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
                    }
                    let leadingShape = Array(rangeX.shape.dropLast())
                    let canonicalShape = leadingShape + [self.outputDims]
                    if expertOutput.shape != canonicalShape {
                        expertOutput = expertOutput.reshaped(canonicalShape)
                    }
                    expertResults.append(expertOutput)
                }
            } else {
                // iOS mmap fallback — original sequential path with per-expert eval
                for r in ranges {
                    let rangeX = x[r.start ..< r.end]
                    let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
                    let w = self.weight[r.id ..< r.id + 1]
                    MLX.eval(w)
                    MLXFast.prefault(w)
                    let expertScales = self.scales[r.id ..< r.id + 1]
                    var expertBiases: MLXArray? = nil
                    if let b = self.biases { expertBiases = b[r.id ..< r.id + 1] }
                    var expertOutput = MLX.gatherQuantizedMM(
                        rangeX, w,
                        scales: expertScales, biases: expertBiases,
                        rhsIndices: expertIndices, transpose: true,
                        groupSize: self.groupSize, bits: self.bits, mode: mode, sortedIndices: true
                    )
                    if let bias = self.bias {
                        let biasSlice = bias[r.id ..< r.id + 1]
                        expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
                    }
                    let leadingShape = Array(rangeX.shape.dropLast())
                    let canonicalShape = leadingShape + [self.outputDims]
                    if expertOutput.shape != canonicalShape {
                        expertOutput = expertOutput.reshaped(canonicalShape)
                    }
                    MLX.eval(expertOutput)
                    expertResults.append(expertOutput)
                }
            }

            // Batch eval all expert outputs at once (directNVMe path)
            if let _ = ssdInfo, !expertResults.isEmpty {
                MLX.eval(expertResults)
            }

            if expertResults.isEmpty {
                var outShape = x.shape
                outShape[outShape.count - 1] = self.outputDims
                return MLXArray.zeros(outShape).asType(.float16)
            }
            // PAPPS Heuristic: Prefetch exactly these experts so they are in cache for the N+1 token.
            if let _ = ssdInfo {
                let uniqueIndices = Set(cpuIndices)
                for _ in uniqueIndices {
                    // MLXFast.pappsPrefetch(
                    //     safetensorsPath: info.path,
                    //     tensorName: info.tensorName,
                    //     expertIndex: idx
                    // )
                }
            }

            return MLX.concatenated(expertResults, axis: 0)
        }

        var result = MLX.gatherQuantizedMM(
            x,
            self.weight,
            scales: self.scales,
            biases: self.biases,
            rhsIndices: indices,
            transpose: true,
            groupSize: self.groupSize,
            bits: self.bits,
            mode: mode,
            sortedIndices: sortedIndices
        )

        if let bias = self.bias {
            result = result + MLX.expandedDimensions(bias[indices], axis: -2)
        }

        return result
    }


    /// Allocate zero-filled weight buffers for `count` experts (lazy, not yet eval'd).
    override public func allocateExpertBuffers(_ count: Int) -> [MLXArray] {
        var buffers = [MLXArray]()
        for _ in 0..<count {
            buffers.append(MLXArray.zeros([1, self.weight.dim(1), self.weight.dim(2)]).asType(self.weight.dtype))
        }
        return buffers
    }

    /// Load expert weights from SSD into pre-allocated (eval'd) buffers.
    public func loadExpertWeights(_ buffers: [MLXArray], ranges: [ExpertRange], ssdInfo: (path: String, tensorName: String)) {
        for (i, r) in ranges.enumerated() {
            let ssd = self.resolveSSDInfo(expertIndex: r.id) ?? (ssdInfo.path, ssdInfo.tensorName, UInt32(r.id))
            MLXFast.preadInto(
                buffers[i],
                safetensorsPath: ssd.path,
                tensorName: ssd.tensorName,
                expertIndex: ssd.readIndex
            )
        }
    }

    /// Compute expert outputs using pre-loaded weight buffers. Returns LAZY result (no eval).
    override public func computeExperts(_ x: MLXArray, buffers: [MLXArray], ranges: [ExpertRange]) -> MLXArray {
        var expertResults = [MLXArray]()
        for (i, r) in ranges.enumerated() {
            let rangeX = x[r.start ..< r.end]
            let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
            let expertScales = self.scales[r.id ..< r.id + 1]
            var expertBiases: MLXArray? = nil
            if let b = self.biases { expertBiases = b[r.id ..< r.id + 1] }

            var expertOutput = MLX.gatherQuantizedMM(
                rangeX, buffers[i],
                scales: expertScales, biases: expertBiases,
                rhsIndices: expertIndices, transpose: true,
                groupSize: self.groupSize, bits: self.bits, mode: mode, sortedIndices: true
            )
            if let bias = self.bias {
                let biasSlice = bias[r.id ..< r.id + 1]
                expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
            }
            let leadingShape = Array(rangeX.shape.dropLast())
            let canonicalShape = leadingShape + [self.outputDims]
            if expertOutput.shape != canonicalShape {
                expertOutput = expertOutput.reshaped(canonicalShape)
            }
            expertResults.append(expertOutput)
        }

        if expertResults.isEmpty {
            var outShape = x.shape
            outShape[outShape.count - 1] = self.outputDims
            return MLXArray.zeros(outShape).asType(.float16)
        }
        return MLX.concatenated(expertResults, axis: 0)
    }

    /// Stacked-buffer fused-matmul variant of `computeExperts`. Replaces the
    /// per-expert `gatherQuantizedMM` loop (one dispatch per expert) with a
    /// single dispatch over the full stacked weight buffer.
    ///
    /// - Parameters:
    ///   - x: input activations, shape `[totalTokens, ..., inputDims]`.
    ///   - stackedBuffer: weight buffer, shape `[CACHE_SLOTS, outputDims, inputDims]`.
    ///       Slots are populated externally via `MLXFast.preadIntoOffset`.
    ///   - slotPerToken: uint32 array mapping each token (along axis 0 of `x`)
    ///       to a slot index in `stackedBuffer`. Built from the routing.
    ///   - slotExperts: per-slot expert IDs (`0..<numExperts`). Used to gather
    ///       per-slot scales/biases from `self.scales` and `self.biases`.
    override public func computeExpertsFused(
        _ x: MLXArray,
        stackedBuffer: MLXArray,
        slotPerToken: MLXArray,
        slotExperts: [Int32]
    ) -> MLXArray {
        let slotExpertsMLX = MLXArray(slotExperts).asType(.uint32)
        // Gather scales/biases for the experts currently in our slots.
        // Result shape: [N_slots, outputDims, inputDims / groupSize].
        let stackedScales = MLX.take(self.scales, slotExpertsMLX, axis: 0)
        var stackedBiases: MLXArray? = nil
        if let b = self.biases { stackedBiases = MLX.take(b, slotExpertsMLX, axis: 0) }

        // slotPerToken holds LRU cache-slot ids: grouped in runs but not ascending, so they must not
        // be declared sorted (mlx core 0.32 requires ascending ids for sortedIndices: true).
        var output = MLX.gatherQuantizedMM(
            x, stackedBuffer,
            scales: stackedScales,
            biases: stackedBiases,
            rhsIndices: slotPerToken,
            transpose: true,
            groupSize: self.groupSize, bits: self.bits, mode: mode, sortedIndices: false
        )

        // Optional per-token bias add (gathered from per-slot bias).
        if let bias = self.bias {
            let stackedBias = MLX.take(bias, slotExpertsMLX, axis: 0)             // [N_slots, outputDims]
            let perTokenBias = MLX.take(stackedBias, slotPerToken, axis: 0)       // [tokens, outputDims]
            output = output + MLX.expandedDimensions(perTokenBias, axis: -2)
        }

        let leadingShape = Array(x.shape.dropLast())
        let canonicalShape = leadingShape + [self.outputDims]
        if output.shape != canonicalShape {
            output = output.reshaped(canonicalShape)
        }
        return output
    }
}

public class ExpertStreamerManager {
    nonisolated(unsafe) public static var shared: ExpertStreamerManager?

    public let weightMap: [String: String]

    public init(modelDirectory: URL) {
        var map = [String: String]()
        let indexUrl = modelDirectory.appendingPathComponent("model.safetensors.index.json")
        if let data = try? Data(contentsOf: indexUrl),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let weightMapJson = json["weight_map"] as? [String: String] {
            map = weightMapJson
        }
        self.weightMap = map
    }

    public func getFile(for tensorName: String) -> String? {
        return weightMap[tensorName]
    }
}

public final class SSDStreamMetrics: @unchecked Sendable {
    public static let shared = SSDStreamMetrics()
    private var totalBytes: Int = 0
    private var totalTimeNs: UInt64 = 0
    private var readCount: Int = 0
    private var lastLogTimeNs: UInt64 = DispatchTime.now().uptimeNanoseconds
    private let lock = NSLock()
    
    public func record(bytes: Int, timeNs: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        totalBytes += bytes
        totalTimeNs += timeNs
        readCount += 1
        
        let now = DispatchTime.now().uptimeNanoseconds
        if now - lastLogTimeNs >= 1_000_000_000 {
            let count = readCount
            _ = totalBytes
            _ = totalTimeNs
            
            self.readCount = 0
            self.totalBytes = 0
            self.totalTimeNs = 0
            self.lastLogTimeNs = now
            
            if count > 0 {
                // let mb = Double(bytes) / (1024.0 * 1024.0)
                // let avgMs = (Double(ns) / 1_000_000.0) / Double(count)
                // print(String(format: "[⚡️ SSD Stream] %.1f MB/s over %d chunks | Avg latency per chunk: %.6f ms", mb, count, avgMs))
                // fflush(stdout)
            }
        }
    }
}


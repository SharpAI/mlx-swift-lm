// SharpAI fork overlay: MiniCPM-V 4.7 still image processor. Not part of upstream mlx-swift-lm.
// Follows mlx-vlm minicpmv4_7 and its inherited minicpmv4_6 image processor.

import Foundation
import MLX
import MLXLMCommon

public struct SharpAIMinicpmv47ProcessorConfiguration: Decodable, Sendable {
    public let maxSliceNums: Int
    public let patchSize: Int
    public let scaleResolution: Int
    public let sliceMode: Bool
    public let useImageId: Bool
    public let downsampleMode: String
    public let imageMean: [Float]
    public let imageStd: [Float]

    enum CodingKeys: String, CodingKey {
        case maxSliceNums = "max_slice_nums"
        case patchSize = "patch_size"
        case scaleResolution = "scale_resolution"
        case sliceMode = "slice_mode"
        case useImageId = "use_image_id"
        case downsampleMode = "downsample_mode"
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case normMean = "norm_mean"
        case normStd = "norm_std"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        maxSliceNums = try container.decodeIfPresent(Int.self, forKey: .maxSliceNums) ?? 9
        patchSize = try container.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
        scaleResolution = try container.decodeIfPresent(Int.self, forKey: .scaleResolution) ?? 448
        sliceMode = try container.decodeIfPresent(Bool.self, forKey: .sliceMode) ?? true
        useImageId = try container.decodeIfPresent(Bool.self, forKey: .useImageId) ?? true
        downsampleMode =
            try container.decodeIfPresent(String.self, forKey: .downsampleMode) ?? "16x"
        imageMean =
            try container.decodeIfPresent([Float].self, forKey: .imageMean)
            ?? container.decodeIfPresent([Float].self, forKey: .normMean) ?? [0.5, 0.5, 0.5]
        imageStd =
            try container.decodeIfPresent([Float].self, forKey: .imageStd)
            ?? container.decodeIfPresent([Float].self, forKey: .normStd) ?? [0.5, 0.5, 0.5]
    }
}

public struct SharpAIMinicpmv47Processor: UserInputProcessor {

    private let configuration: SharpAIMinicpmv47ProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(
        _ configuration: SharpAIMinicpmv47ProcessorConfiguration, tokenizer: any Tokenizer
    ) {
        self.configuration = configuration
        self.tokenizer = tokenizer
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        guard input.videos.isEmpty, input.audios.isEmpty else {
            throw ModelFactoryError.invalidConfiguration(
                "minicpmv4_7: this processor accepts still images only")
        }
        var preparedInput = input.removingSpecialTokenLabels(using: tokenizer)
        if case .text(let text) = input.prompt, !input.images.isEmpty {
            preparedInput = UserInput(
                chat: [.user(text, images: input.images)], processing: input.processing,
                tools: input.tools, additionalContext: input.additionalContext)
        }
        let messages = Qwen3VLMessageGenerator().generate(from: preparedInput)
        let marker = try Self.singleToken(Self.imageMarker, tokenizer: tokenizer)
        let rawTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        let markerCount = rawTokens.filter { $0 == marker }.count
        guard markerCount == input.images.count else {
            throw SharpAIMinicpmv47Error.placeholderMismatch(
                expected: markerCount, actual: input.images.count)
        }
        guard !input.images.isEmpty else {
            return LMInput(tokens: MLXArray(rawTokens).expandedDimensions(axis: 0))
        }

        let processed = try preprocess(input.images)
        let expanded = try Self.expandImageMarkers(
            rawTokens, marker: marker, images: processed.images,
            configuration: configuration, tokenizer: tokenizer)
        return LMInput(
            text: .init(tokens: MLXArray(expanded).expandedDimensions(axis: 0)),
            image: .init(pixels: processed.pixels, frames: processed.frames))
    }

    static let imageMarker = "<|image_pad|>"

    private func preprocess(_ images: [UserInput.Image]) throws -> Processed {
        let decoded = try images.map(RGB8Image.init)
        return try Self.preprocess(decoded, configuration: configuration)
    }

    struct Processed {
        let pixels: MLXArray
        let frames: [THW]
        let images: [ImageCrops]
    }

    struct ImageCrops {
        let grid: (x: Int, y: Int)?
        let patchGrids: [(height: Int, width: Int)]
    }

    static func preprocess(
        _ images: [RGB8Image], configuration: SharpAIMinicpmv47ProcessorConfiguration
    ) throws -> Processed {
        guard configuration.patchSize > 0, configuration.scaleResolution > 0,
            configuration.imageMean.count == 3, configuration.imageStd.count == 3,
            configuration.downsampleMode == "4x" || configuration.downsampleMode == "16x"
        else {
            throw ModelFactoryError.invalidConfiguration("minicpmv4_7: invalid processor settings")
        }

        var crops = [([Float], Int)]()
        var frames = [THW]()
        var results = [ImageCrops]()
        for image in images {
            let grid =
                configuration.sliceMode
                ? slicingGrid(
                    width: image.width, height: image.height,
                    scale: configuration.scaleResolution, maximum: configuration.maxSliceNums)
                : nil
            let thumbnailSize: (width: Int, height: Int)
            let sliceSize: (width: Int, height: Int)?
            if let grid {
                thumbnailSize = bestResize(
                    width: image.width, height: image.height, scale: configuration.scaleResolution,
                    patchSize: configuration.patchSize, allowUpscale: false)
                let cropWidth = ensureDivide(image.width, grid.x) / grid.x
                let cropHeight = ensureDivide(image.height, grid.y) / grid.y
                sliceSize = bestResize(
                    width: cropWidth, height: cropHeight,
                    scale: configuration.scaleResolution, patchSize: configuration.patchSize,
                    allowUpscale: true)
            } else {
                thumbnailSize = bestResize(
                    width: image.width, height: image.height, scale: configuration.scaleResolution,
                    patchSize: configuration.patchSize, allowUpscale: true)
                sliceSize = nil
            }

            var imageGrids = [(height: Int, width: Int)]()
            func appendCrop(_ resized: RGB8Image) {
                let size = (width: resized.width, height: resized.height)
                let patchGrid = (
                    height: size.height / configuration.patchSize,
                    width: size.width / configuration.patchSize
                )
                imageGrids.append(patchGrid)
                frames.append(THW(1, patchGrid.height, patchGrid.width))
                crops.append(
                    (
                        pack(
                            resized, patchSize: configuration.patchSize,
                            mean: configuration.imageMean, std: configuration.imageStd),
                        patchGrid.height * patchGrid.width * configuration.patchSize
                    ))
            }
            appendCrop(
                image.resizedPILBicubic(
                    width: thumbnailSize.width, height: thumbnailSize.height))
            if let grid, let sliceSize {
                let refined = image.resizedPILBicubic(
                    width: sliceSize.width * grid.x, height: sliceSize.height * grid.y)
                for row in 0 ..< grid.y {
                    for col in 0 ..< grid.x {
                        appendCrop(
                            refined.cropped(
                                x: col * sliceSize.width, y: row * sliceSize.height,
                                width: sliceSize.width, height: sliceSize.height))
                    }
                }
            }
            results.append(ImageCrops(grid: grid, patchGrids: imageGrids))
        }

        let patch = configuration.patchSize
        let totalPatchColumns =
            results.flatMap(\.patchGrids)
            .reduce(0) { $0 + $1.height * $1.width } * patch
        var packed = [Float](repeating: 0, count: patch * totalPatchColumns * 3)
        var columnOffset = 0
        for (crop, cropColumns) in crops {
            for row in 0 ..< patch {
                let source = row * cropColumns * 3
                let destination = (row * totalPatchColumns + columnOffset) * 3
                packed.replaceSubrange(
                    destination ..< destination + cropColumns * 3,
                    with: crop[source ..< source + cropColumns * 3])
            }
            columnOffset += cropColumns
        }
        let pixels = MLXArray(packed).reshaped(1, patch, totalPatchColumns, 3)
        return Processed(pixels: pixels, frames: frames, images: results)
    }

    static func expandImageMarkers(
        _ tokens: [Int], marker: Int, images: [ImageCrops],
        configuration: SharpAIMinicpmv47ProcessorConfiguration, tokenizer: any Tokenizer
    ) throws -> [Int] {
        let locations = tokens.indices.filter { tokens[$0] == marker }
        guard locations.count == images.count else {
            throw SharpAIMinicpmv47Error.placeholderMismatch(
                expected: locations.count, actual: images.count)
        }
        let divisor = configuration.downsampleMode == "16x" ? 16 : 4
        let imageStart = try singleToken("<image>", tokenizer: tokenizer)
        let imageEnd = try singleToken("</image>", tokenizer: tokenizer)
        let sliceStart = try singleToken("<slice>", tokenizer: tokenizer)
        let sliceEnd = try singleToken("</slice>", tokenizer: tokenizer)
        let imageIdStart = try singleToken("<image_id>", tokenizer: tokenizer)
        let imageIdEnd = try singleToken("</image_id>", tokenizer: tokenizer)
        let pad = marker
        let newline = tokenizer.encode(text: "\n", addSpecialTokens: false)
        var result = [Int]()
        var cursor = 0
        for (index, image) in images.enumerated() {
            let location = locations[index]
            result += tokens[cursor ..< location]
            if configuration.useImageId {
                result += [imageIdStart]
                result += tokenizer.encode(text: String(index), addSpecialTokens: false)
                result += [imageIdEnd]
            }
            guard let thumb = image.patchGrids.first else {
                throw SharpAIMinicpmv47Error.invalidPixelShape([])
            }
            result += [imageStart]
            result += Array(repeating: pad, count: thumb.height * thumb.width / divisor)
            result += [imageEnd]
            if let grid = image.grid {
                guard image.patchGrids.count == grid.x * grid.y + 1 else {
                    throw SharpAIMinicpmv47Error.canvasGridMismatch("slice count differs from grid")
                }
                for row in 0 ..< grid.y {
                    for col in 0 ..< grid.x {
                        let crop = image.patchGrids[1 + row * grid.x + col]
                        result += [sliceStart]
                        result += Array(repeating: pad, count: crop.height * crop.width / divisor)
                        result += [sliceEnd]
                    }
                    if row + 1 < grid.y { result += newline }
                }
            }
            cursor = location + 1
        }
        result += tokens[cursor...]
        return result
    }

    static func singleToken(_ token: String, tokenizer: any Tokenizer) throws -> Int {
        guard let id = tokenizer.singleTokenID(for: token) else {
            throw ModelFactoryError.invalidConfiguration(
                "minicpmv4_7: tokenizer does not have a single token for \(token)")
        }
        return id
    }

    static func slicingGrid(width: Int, height: Int, scale: Int, maximum: Int) -> (x: Int, y: Int)?
    {
        let multiple = min(Int(ceil(Double(width * height) / Double(scale * scale))), maximum)
        guard multiple > 1 else { return nil }
        var candidates = [(Int, Int)]()
        for count in [multiple - 1, multiple, multiple + 1] where count > 1 && count <= maximum {
            for x in 1 ... count where count % x == 0 {
                candidates.append((x, count / x))
            }
        }
        let ratio = log(Double(width) / Double(max(height, 1)))
        guard
            let best = candidates.min(by: {
                abs(ratio - log(Double($0.0) / Double($0.1)))
                    < abs(ratio - log(Double($1.0) / Double($1.1)))
            })
        else { return nil }
        return (best.0, best.1)
    }

    static func ensureDivide(_ length: Int, _ divisor: Int) -> Int {
        max(Int((Double(length) / Double(divisor)).rounded(.toNearestOrEven)) * divisor, divisor)
    }

    static func bestResize(
        width: Int, height: Int, scale: Int, patchSize: Int, allowUpscale: Bool
    ) -> (width: Int, height: Int) {
        var width = width
        var height = height
        if width * height > scale * scale || allowUpscale {
            let ratio = Double(width) / Double(max(height, 1))
            height = Int(Double(scale) / sqrt(max(ratio, 1e-6)))
            width = Int(Double(height) * ratio)
        }
        let multiple = patchSize * 4
        return (ensureDivide(width, multiple), ensureDivide(height, multiple))
    }

    private static func pack(
        _ image: RGB8Image, patchSize: Int, mean: [Float], std: [Float]
    ) -> [Float] {
        let gridHeight = image.height / patchSize
        let gridWidth = image.width / patchSize
        let packedWidth = gridHeight * gridWidth * patchSize
        var values = [Float](repeating: 0, count: patchSize * packedWidth * 3)
        for patchY in 0 ..< gridHeight {
            for patchX in 0 ..< gridWidth {
                let patchIndex = patchY * gridWidth + patchX
                for innerY in 0 ..< patchSize {
                    for innerX in 0 ..< patchSize {
                        let source =
                            ((patchY * patchSize + innerY) * image.width
                                + patchX * patchSize + innerX) * 3
                        let destination =
                            (innerY * packedWidth + patchIndex * patchSize + innerX) * 3
                        for channel in 0 ..< 3 {
                            values[destination + channel] =
                                (Float(image.bytes[source + channel]) / 255 - mean[channel])
                                / std[channel]
                        }
                    }
                }
            }
        }
        return values
    }
}

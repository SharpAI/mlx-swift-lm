// SharpAI fork overlay: minicpmv4_7 creator. Not part of upstream mlx-swift-lm.
//
// The aggregate overlay wires the creator into VLMTypeRegistry and the processor into its registry.

import Foundation
import MLXLMCommon

public enum SharpAIMinicpmv47Overlay {

    public static let processorType = "MiniCPMV4_7Processor"

    /// Creators keyed by `model_type`, same closure shape as `VLMTypeRegistry`.
    nonisolated(unsafe) public static let creators: [String: (Data) throws -> any LanguageModel] = [
        "minicpmv4_7": { data in
            let configuration = try JSONDecoder.json5().decode(
                SharpAIMinicpmv47Configuration.self, from: data)
            try configuration.validateModelConfiguration()
            return try SharpAIMinicpmv47(configuration)
        }
    ]

    public static func makeProcessor(
        configurationData: Data, tokenizer: any Tokenizer
    ) throws -> any UserInputProcessor {
        let configuration = try JSONDecoder.json5().decode(
            SharpAIMinicpmv47ProcessorConfiguration.self, from: configurationData)
        return SharpAIMinicpmv47Processor(configuration, tokenizer: tokenizer)
    }
}

public struct SharpAIMinicpmv47ProcessorLoadingResolver: VLMProcessorLoadingResolver {
    public init() {}

    public func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        guard context.modelType == "minicpmv4_7" else { return nil }
        return VLMProcessorConfiguration(
            data: Data("{}".utf8), processorType: SharpAIMinicpmv47Overlay.processorType)
    }

    public func processorType(
        for context: VLMProcessorLoadingContext, declaredProcessorType: String?
    ) throws -> String? {
        context.modelType == "minicpmv4_7" ? SharpAIMinicpmv47Overlay.processorType : nil
    }

    static func resolvedConfiguration(
        directory: URL, modelConfiguration: Data, selectedConfiguration: Data,
        selectedFilename: String
    ) throws -> Data {
        let preprocessorURL = directory.appending(component: "preprocessor_config.json")
        let processorURL = directory.appending(component: "processor_config.json")
        let preprocessorData: Data
        if selectedFilename == preprocessorURL.lastPathComponent {
            preprocessorData = selectedConfiguration
        } else if FileManager.default.fileExists(atPath: preprocessorURL.path) {
            preprocessorData = try Data(contentsOf: preprocessorURL)
        } else {
            preprocessorData = selectedConfiguration
        }
        let processorData: Data
        if selectedFilename == processorURL.lastPathComponent {
            processorData = selectedConfiguration
        } else if FileManager.default.fileExists(atPath: processorURL.path) {
            processorData = try Data(contentsOf: processorURL)
        } else {
            processorData = selectedConfiguration
        }
        let preprocessor = try jsonObject(preprocessorData)
        let processor = try jsonObject(processorData)
        let model = try jsonObject(modelConfiguration)

        var merged = preprocessor
        if let imageProcessor = processor["image_processor"] as? [String: Any] {
            merged.merge(imageProcessor) { _, new in new }
        }
        if merged["downsample_mode"] == nil {
            merged["downsample_mode"] = model["downsample_mode"] as? String ?? "16x"
        }
        merged["processor_class"] = SharpAIMinicpmv47Overlay.processorType
        return try JSONSerialization.data(withJSONObject: merged, options: [.sortedKeys])
    }

    private static func jsonObject(_ data: Data) throws -> [String: Any] {
        guard
            let object = try JSONSerialization.jsonObject(
                with: data, options: [.json5Allowed]) as? [String: Any]
        else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: [], debugDescription: "Expected a MiniCPM-V processor JSON object.")
            )
        }
        return object
    }
}

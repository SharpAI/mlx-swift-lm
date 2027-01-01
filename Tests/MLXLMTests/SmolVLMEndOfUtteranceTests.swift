// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// SmolVLM / Idefics3 end each turn with `<end_of_utterance>`. Converted checkpoints
/// carry no generation_config.json naming it as EOS, so the loader must supply it.
@Suite("SmolVLM end_of_utterance stop token")
struct SmolVLMEndOfUtteranceTests {

    @Test("idefics3 and smolvlm stop on <end_of_utterance>", arguments: ["idefics3", "smolvlm"])
    func stopsOnEndOfUtterance(modelType: String) {
        #expect(vlmDefaultExtraEOSTokens(forModelType: modelType) == ["<end_of_utterance>"])
    }

    @Test("other model types add no default extra stop tokens")
    func otherModelTypesAddNothing() {
        for modelType in ["llama", "qwen2_vl", "gemma3", ""] {
            #expect(vlmDefaultExtraEOSTokens(forModelType: modelType).isEmpty, "\(modelType)")
        }
    }

    /// The factory's `_load` must wire the default into the loaded configuration, not just
    /// the helper. Uses a tiny synthetic idefics3 checkpoint with no generation_config.json.
    @Test("the model factory adds <end_of_utterance> to an idefics3 checkpoint without generation_config")
    func factoryAddsEndOfUtterance() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("SmolVLMEndOfUtterance-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let text: [String: Any] = [
            "model_type": "llama", "hidden_size": 32, "num_hidden_layers": 2,
            "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "vocab_size": 100, "rms_norm_eps": 1e-5,
            "rope_theta": 10000, "max_position_embeddings": 512, "eos_token_id": 2,
        ]
        let configuration: [String: Any] = [
            "model_type": "idefics3", "image_token_index": 10, "image_token_id": 10,
            "vocab_size": 100, "text_config": text, "scale_factor": 2,
            "vision_config": [
                "model_type": "siglip_vision_model", "hidden_size": 32,
                "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 64,
                "patch_size": 4, "image_size": 16,
            ],
        ]
        let configurationData = try JSONSerialization.data(withJSONObject: configuration)
        try configurationData.write(to: directory.appendingPathComponent("config.json"))
        try Data(
            #"{"processor_class": "Idefics3Processor", "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "size": {"longest_edge": 16}}"#
                .utf8
        ).write(to: directory.appendingPathComponent("preprocessor_config.json"))

        let source = try await VLMTypeRegistry.shared.createModel(
            configuration: configurationData, modelType: "idefics3")
        source.train(false)
        eval(source)
        try save(
            arrays: Dictionary(uniqueKeysWithValues: source.parameters().flattened()),
            url: directory.appendingPathComponent("model.safetensors"))

        let context = try await VLMModelFactory.shared.load(
            from: directory, using: SmolVLMEndOfUtteranceStubTokenizerLoader())

        #expect(context.configuration.extraEOSTokens.contains("<end_of_utterance>"))
    }
}

private struct SmolVLMEndOfUtteranceStubTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer {
        SmolVLMEndOfUtteranceStubTokenizer()
    }
}

/// Minimal tokenizer: the factory load never encodes or decodes text.
private struct SmolVLMEndOfUtteranceStubTokenizer: Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [1, 2, 3, 4] }
}

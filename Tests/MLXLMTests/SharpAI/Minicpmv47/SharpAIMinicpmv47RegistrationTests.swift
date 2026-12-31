// SharpAI fork overlay tests for the minicpmv4_7 creator. Not part of upstream.

import Foundation
import MLX
import MLXLMCommon
@testable import MLXVLM
import XCTest

final class SharpAIMinicpmv47RegistrationTests: XCTestCase {

    func testCreatorIsRegisteredForModelType() {
        XCTAssertNotNil(SharpAIMinicpmv47Overlay.creators["minicpmv4_7"])
        XCTAssertNotNil(SharpAIVLMModelOverlays.processors[SharpAIMinicpmv47Overlay.processorType])
    }

    func testProcessorResolverSuppliesTheCheckpointProcessorType() throws {
        let context = VLMProcessorLoadingContext(
            modelId: "local", modelType: "minicpmv4_7", configurationData: Data("{}".utf8))
        let registry = VLMProcessorLoadingRegistry.shared
        XCTAssertEqual(
            try registry.processorType(for: context, declaredProcessorType: nil),
            SharpAIMinicpmv47Overlay.processorType)
        XCTAssertEqual(
            try registry.processorType(for: context, declaredProcessorType: "UnknownProcessor"),
            SharpAIMinicpmv47Overlay.processorType)
        XCTAssertEqual(
            try registry.fallbackProcessorConfiguration(for: context)?.processorType,
            SharpAIMinicpmv47Overlay.processorType)
    }

    func testValidConfigBuildsModel() throws {
        guard let creator = SharpAIMinicpmv47Overlay.creators["minicpmv4_7"] else {
            XCTFail("minicpmv4_7 creator missing")
            return
        }

        let model = try creator(Data(SharpAIMinicpmv47Fixtures.tinyJSON.utf8))
        XCTAssertTrue(model is SharpAIMinicpmv47)
    }

    func testConfigWithoutTextBlockFailsBeforeConstruction() throws {
        guard let creator = SharpAIMinicpmv47Overlay.creators["minicpmv4_7"] else {
            XCTFail("minicpmv4_7 creator missing")
            return
        }

        XCTAssertThrowsError(try creator(Data("{ \"model_type\": \"minicpmv4_7\" }".utf8)))
    }

    func testEmptyModelTypeFailsBeforeConstruction() throws {
        guard let creator = SharpAIMinicpmv47Overlay.creators["minicpmv4_7"] else {
            XCTFail("minicpmv4_7 creator missing")
            return
        }

        XCTAssertThrowsError(try creator(Data("{ \"model_type\": \"\" }".utf8)))
    }

    func testProcessorConfigurationMergesBothCheckpointFiles() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("minicpmv47-config-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"image_mean":[0.5,0.5,0.5],"max_slice_nums":4}"#.utf8)
            .write(to: directory.appendingPathComponent("preprocessor_config.json"))
        try Data(
            #"{"processor_class":"MiniCPMV4_7Processor","image_processor":{"max_slice_nums":9,"patch_size":14,"scale_resolution":448,"slice_mode":true,"use_image_id":true,"image_std":[0.5,0.5,0.5]}}"#
                .utf8
        )
        .write(to: directory.appendingPathComponent("processor_config.json"))

        let context = VLMProcessorLoadingContext(
            modelId: "local", modelType: "minicpmv4_7",
            configurationData: Data(#"{"downsample_mode":"4x"}"#.utf8))
        let resolved = try await resolveProcessorConfiguration(
            from: directory, context: context, registry: .shared)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: resolved.data) as? [String: Any])
        XCTAssertEqual(object["processor_class"] as? String, "MiniCPMV4_7Processor")
        XCTAssertEqual(object["max_slice_nums"] as? Int, 9)
        XCTAssertEqual(object["patch_size"] as? Int, 14)
        XCTAssertEqual(object["downsample_mode"] as? String, "4x")
        XCTAssertEqual(object["image_mean"] as? [Double], [0.5, 0.5, 0.5])
    }

    func testProcessorConfigurationUsesProcessorFileWhenPreprocessorIsMissing() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("minicpmv47-config-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let processor =
            #"{"processor_class":"MiniCPMV4_7Processor","image_processor":{"max_slice_nums":9,"patch_size":14,"scale_resolution":448,"slice_mode":true,"use_image_id":true,"downsample_mode":"16x","image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}}"#
        try Data(processor.utf8).write(
            to: directory.appendingPathComponent("processor_config.json"))

        let context = VLMProcessorLoadingContext(
            modelId: "local", modelType: "minicpmv4_7", configurationData: Data("{}".utf8))
        let resolved = try await resolveProcessorConfiguration(
            from: directory, context: context, registry: .shared)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: resolved.data) as? [String: Any])
        XCTAssertEqual(object["downsample_mode"] as? String, "16x")
        XCTAssertEqual(object["max_slice_nums"] as? Int, 9)
    }

    /// Formerly skipped. The model class now exists, so this runs a real tiny forward pass.
    func testTinyForwardPass() throws {
        let config = try JSONDecoder.json5().decode(
            SharpAIMinicpmv47Configuration.self,
            from: Data(SharpAIMinicpmv47Fixtures.tinyJSON.utf8))
        let model = try SharpAIMinicpmv47(config)

        let tokens = MLXArray([Int32(1), Int32(2), Int32(3)]).reshaped(1, 3)
        let output = model.callAsFunction(
            LMInput.Text(tokens: tokens), cache: nil, state: nil)
        XCTAssertEqual(output.logits.shape, [1, 3, 128])

        // 56px / patch 14 = 4x4 patches. Window merger gives 2x2, MLP merger gives one token.
        let slice = MLXRandom.normal([56, 56, 3])
        let encoded = try model.encodeSlice(slice)
        XCTAssertEqual(encoded.shape, [1, 32])
    }
}

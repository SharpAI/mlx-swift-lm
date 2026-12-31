import Foundation
import MLX
import MLXLMCommon
import XCTest

@testable import MLXVLM

final class SharpAIMinicpmv47ProcessorTests: XCTestCase {

    func testSlicedImageProducesThumbnailThenSliceGrids() throws {
        let image = Self.image(width: 640, height: 480)
        let processed = try SharpAIMinicpmv47Processor.preprocess(
            [image], configuration: Self.configuration())

        XCTAssertEqual(processed.images.count, 1)
        XCTAssertEqual(processed.images[0].grid?.x, 2)
        XCTAssertEqual(processed.images[0].grid?.y, 1)
        XCTAssertEqual(
            processed.images[0].patchGrids.map { [$0.height, $0.width] },
            [[28, 36], [40, 28], [40, 28]])
        XCTAssertEqual(
            processed.frames.map { [$0.t, $0.h, $0.w] },
            [
                [1, 28, 36], [1, 40, 28], [1, 40, 28],
            ])
        XCTAssertEqual(processed.pixels.shape, [1, 14, 3_248 * 14, 3])
    }

    func testDifferentImageShapesKeepPerCropGrids() throws {
        let processed = try SharpAIMinicpmv47Processor.preprocess(
            [
                Self.image(width: 448, height: 448, rgb: (10, 20, 30)),
                Self.image(width: 1280, height: 720, rgb: (170, 180, 190)),
            ],
            configuration: Self.configuration())

        XCTAssertEqual(processed.images[0].grid?.x, nil)
        XCTAssertEqual(processed.images[0].patchGrids.map { [$0.height, $0.width] }, [[32, 32]])
        XCTAssertEqual(processed.images[1].grid?.x, 3)
        XCTAssertEqual(processed.images[1].grid?.y, 2)
        XCTAssertEqual(
            processed.images[1].patchGrids.map { [$0.height, $0.width] },
            [[24, 44], [28, 36], [28, 36], [28, 36], [28, 36], [28, 36], [28, 36]])
        XCTAssertEqual(processed.frames.count, 8)
        XCTAssertEqual(processed.pixels.shape, [1, 14, 8_128 * 14, 3])

        let values = processed.pixels.asArray(Float.self)
        let totalColumns = 8_128 * 14
        let secondImageColumn = 32 * 32 * 14
        let sample = (7 * totalColumns + secondImageColumn) * 3
        XCTAssertEqual(values[sample], (170.0 / 255 - 0.5) / 0.5, accuracy: 1e-5)
        XCTAssertEqual(values[sample + 1], (180.0 / 255 - 0.5) / 0.5, accuracy: 1e-5)
        XCTAssertEqual(values[sample + 2], (190.0 / 255 - 0.5) / 0.5, accuracy: 1e-5)
    }

    func testPlaceholderExpansionHasExactImageAndSliceLayout() throws {
        let tokenizer = TestTokenizer()
        let processed = try SharpAIMinicpmv47Processor.preprocess(
            [Self.image(width: 640, height: 480)], configuration: Self.configuration())
        let image = processed.images[0]
        let expanded = try SharpAIMinicpmv47Processor.expandImageMarkers(
            [77, 248_056, 88], marker: 248_056, images: [image],
            configuration: Self.configuration(), tokenizer: tokenizer)

        var expected = [77, 90, 15, 91, 10]
        expected += Array(repeating: 248_056, count: 63)
        expected += [11]
        for _ in 0 ..< 2 {
            expected += [12]
            expected += Array(repeating: 248_056, count: 70)
            expected += [13]
        }
        expected += [88]
        XCTAssertEqual(expanded, expected)
    }

    func testTwoImagesExpandInPromptOrderWithNewlineBetweenSliceRows() throws {
        let tokenizer = TestTokenizer()
        let processed = try SharpAIMinicpmv47Processor.preprocess(
            [
                Self.image(width: 448, height: 448, rgb: (10, 20, 30)),
                Self.image(width: 1280, height: 720, rgb: (170, 180, 190)),
            ],
            configuration: Self.configuration())
        let expanded = try SharpAIMinicpmv47Processor.expandImageMarkers(
            [248_056, 198, 248_056], marker: 248_056, images: processed.images,
            configuration: Self.configuration(), tokenizer: tokenizer)

        var expected = [90, 15, 91, 10]
        expected += Array(repeating: 248_056, count: 64)
        expected += [11, 198, 90, 16, 91, 10]
        expected += Array(repeating: 248_056, count: 66)
        expected += [11]
        for row in 0 ..< 2 {
            for _ in 0 ..< 3 {
                expected += [12]
                expected += Array(repeating: 248_056, count: 63)
                expected += [13]
            }
            if row == 0 { expected += [198] }
        }
        XCTAssertEqual(expanded, expected)
    }

    private static func configuration() -> SharpAIMinicpmv47ProcessorConfiguration {
        let data = Data(
            #"{"max_slice_nums":9,"patch_size":14,"scale_resolution":448,"slice_mode":true,"use_image_id":true,"downsample_mode":"16x","image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}"#
                .utf8)
        return try! JSONDecoder().decode(SharpAIMinicpmv47ProcessorConfiguration.self, from: data)
    }

    private static func image(
        width: Int, height: Int, rgb: (UInt8, UInt8, UInt8) = (127, 127, 127)
    ) -> RGB8Image {
        var bytes = [UInt8]()
        bytes.reserveCapacity(width * height * 3)
        for _ in 0 ..< width * height {
            bytes += [rgb.0, rgb.1, rgb.2]
        }
        return RGB8Image(width: width, height: height, bytes: bytes)
    }
}

private struct TestTokenizer: Tokenizer {
    private let tokens: [String: Int] = [
        "<image>": 10, "</image>": 11, "<slice>": 12, "</slice>": 13,
        "<image_id>": 90, "</image_id>": 91, "<|image_pad|>": 248_056,
    ]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        if text == "\n" { return [198] }
        if let id = tokens[text] { return [id] }
        return text.compactMap { Int(String($0)).map { 15 + $0 } }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { tokens[token] }
    func convertIdToToken(_ id: Int) -> String? { tokens.first { $0.value == id }?.key }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

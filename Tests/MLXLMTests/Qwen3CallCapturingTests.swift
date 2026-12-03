import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen3CallCapturingTests: XCTestCase {

    /// `callCapturing` must give sliding-window layers the same windowed mask
    /// as `callAsFunction`, or a prompt longer than the window diverges.
    func testCallCapturingMatchesForwardWithSlidingLayers() throws {
        let json = """
            {
                "model_type": "qwen3", "hidden_size": 32, "num_hidden_layers": 2,
                "intermediate_size": 32, "num_attention_heads": 2,
                "num_key_value_heads": 1, "head_dim": 16, "vocab_size": 32,
                "rms_norm_eps": 0.00001, "rope_theta": 10000,
                "use_sliding_window": true, "sliding_window": 4,
                "layer_types": ["full_attention", "sliding_attention"]
            }
            """
        let config = try JSONDecoder().decode(Qwen3Configuration.self, from: Data(json.utf8))
        try withRandomState(MLXRandom.RandomState(seed: 7)) {
            let model = Qwen3Model(config)
            eval(model)
            let tokens = MLXRandom.randInt(0 ..< 32, [1, 12]).asType(.int32)
            for cached in [false, true] {
                let want = model.model(
                    tokens, cache: cached ? try model.newCache(parameters: nil) : nil)
                let got = model.model.callCapturing(
                    tokens, cache: cached ? try model.newCache(parameters: nil) : nil,
                    captureLayerIDs: []
                ).0
                XCTAssertTrue(allClose(got, want, atol: 1e-5).item(Bool.self), "cached=\(cached)")
            }
        }
    }
}

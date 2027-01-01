// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import MLXVLM
import Testing

/// Records what the chat template receives without needing weights or a real tokenizer.
/// `applyChatTemplate` returns the UTF-8 bytes of every message's text (system and history
/// included) behind a marker, and `encode` returns the raw UTF-8 bytes of the text, so the
/// tests can tell the two paths apart.
private struct ContentTokenizer: Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil

    static let templateMarker = "<tmpl>"

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.utf8.map { Int($0) }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.map { UInt8($0) }, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let text = messages.map { message -> String in
            if let content = message["content"] as? String { return content }
            if let parts = message["content"] as? [[String: any Sendable]] {
                return parts.compactMap { $0["text"] as? String }.joined()
            }
            return ""
        }
        return (Self.templateMarker + text.joined(separator: "\n")).utf8.map { Int($0) }
    }
}

@Suite("Idefics3 text-only prepare")
struct Idefics3TextOnlyPrepareTests {

    private func processor() throws -> Idefics3Processor {
        let json = Data(
            """
            {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
             "size": {"longest_edge": 16}, "image_seq_len": 4}
            """.utf8)
        let configuration = try JSONDecoder().decode(
            Idefics3ProcessorConfiguration.self, from: json)
        return Idefics3Processor(configuration, tokenizer: ContentTokenizer())
    }

    private func decoded(_ input: LMInput) -> String {
        let ids = input.text.tokens.asArray(Int.self)
        return ContentTokenizer().decode(tokenIds: ids, skipSpecialTokens: false)
    }

    @Test("Text-only chat is templated with the system prompt and history")
    func chatKeepsSystemAndHistory() throws {
        let processor = try processor()
        let input = UserInput(chat: [
            .system("You are terse."),
            .user("hello"),
            .assistant("hi"),
            .user("now"),
        ])

        let prepared = try processor.prepare(input: input)

        #expect(
            decoded(prepared)
                == ContentTokenizer.templateMarker + "You are terse.\nhello\nhi\nnow")
        #expect(prepared.image == nil)
        #expect(prepared.text.mask == nil)
    }

    @Test("Raw text prompt is encoded as-is, without a chat template")
    func rawTextPromptIsNotTemplated() throws {
        let processor = try processor()
        let input = UserInput(prompt: .text("raw completion"))

        let prepared = try processor.prepare(input: input)

        #expect(decoded(prepared) == "raw completion")
        #expect(!decoded(prepared).hasPrefix(ContentTokenizer.templateMarker))
    }
}

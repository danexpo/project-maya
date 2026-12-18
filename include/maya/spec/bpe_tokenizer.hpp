#pragma once

// Lightweight zero-dependency GPT-2 byte-level BPE tokenizer for Maya packs
// (<pack>/tokenizer/{vocab.json, merges.txt, token_type.json}).
// Implements DeepSeek-3 (LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM) pre-tokenization
// so maya::spec::symbolic_drafter can run inside maya-ds4 with zero external deps.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::spec {

class BpeTokenizer {
public:
    BpeTokenizer() = default;

    // Load from a pack tokenizer directory containing vocab.json and merges.txt
    // (and optional token_type.json). Returns false on error and sets err.
    bool load(const std::string& tok_dir, std::string& err);

    bool loaded() const { return !id_to_piece_.empty(); }
    size_t vocab_size() const { return id_to_piece_.size(); }

    // Convert one token ID to its UTF-8 piece (special=false: special/control tokens return "").
    std::string token_to_piece(int32_t id) const;

    // Encode UTF-8 text into token IDs (add_special=false, parse_special=false).
    std::vector<int32_t> encode(const std::string& text) const;

private:
    void encode_piece(const std::string& piece, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_piece_;
    std::vector<uint8_t> id_is_special_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    // Merge rank keyed by "left\0right" -> rank (smaller rank merges first).
    std::unordered_map<std::string, int32_t> merges_;
    std::string byte_to_sym_[256];
};

}  // namespace maya::spec

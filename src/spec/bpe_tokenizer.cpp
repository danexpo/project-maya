#include "maya/spec/bpe_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace maya::spec {
namespace {

void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back((char) cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char) (0xC0u | (cp >> 6)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char) (0xE0u | (cp >> 12)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back((char) (0xF0u | (cp >> 18)));
        out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    }
}

inline bool is_utf8_cont(unsigned char c) { return (c & 0xC0u) == 0x80u; }

// Decode one UTF-8 codepoint starting at s[i], advancing i.
// Validates continuation bytes, overlong encodings, surrogate exclusion, and <= 0x10FFFF; invalid bytes advance by 1.
uint32_t next_cp(const std::string& s, size_t& i) {
    const unsigned char c0 = (unsigned char) s[i];
    if (c0 < 0x80u) {
        ++i;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        const unsigned char c1 = (unsigned char) s[i + 1];
        if (is_utf8_cont(c1)) {
            const uint32_t cp = ((uint32_t) (c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
            if (cp >= 0x80u) {
                i += 2;
                return cp;
            }
        }
    } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        const unsigned char c1 = (unsigned char) s[i + 1];
        const unsigned char c2 = (unsigned char) s[i + 2];
        if (is_utf8_cont(c1) && is_utf8_cont(c2)) {
            const uint32_t cp = ((uint32_t) (c0 & 0x0Fu) << 12) | ((uint32_t) (c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                i += 3;
                return cp;
            }
        }
    } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        const unsigned char c1 = (unsigned char) s[i + 1];
        const unsigned char c2 = (unsigned char) s[i + 2];
        const unsigned char c3 = (unsigned char) s[i + 3];
        if (is_utf8_cont(c1) && is_utf8_cont(c2) && is_utf8_cont(c3)) {
            const uint32_t cp = ((uint32_t) (c0 & 0x07u) << 18) | ((uint32_t) (c1 & 0x3Fu) << 12) |
                                ((uint32_t) (c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                i += 4;
                return cp;
            }
        }
    }
    ++i;
    return c0;
}

void build_gpt2_byte_tables(std::string byte_to_sym[256], std::unordered_map<uint32_t, uint8_t>& cp_to_byte) {
    bool direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? (uint32_t) b : extra++;
        std::string sym;
        append_utf8(cp, sym);
        byte_to_sym[b] = std::move(sym);
        cp_to_byte[cp] = (uint8_t) b;
    }
}

bool hex_val(char c, uint32_t& v) {
    if (c >= '0' && c <= '9') { v = (uint32_t) (c - '0'); return true; }
    if (c >= 'a' && c <= 'f') { v = (uint32_t) (10 + c - 'a'); return true; }
    if (c >= 'A' && c <= 'F') { v = (uint32_t) (10 + c - 'A'); return true; }
    return false;
}

bool parse_hex4(const std::string& s, size_t& i, uint32_t& out) {
    if (i + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        uint32_t d = 0;
        if (!hex_val(s[i + k], d)) return false;
        v = (v << 4) | d;
    }
    i += 4;
    out = v;
    return true;
}

bool parse_json_string(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        const unsigned char uc = (unsigned char) s[i];
        const char c = s[i++];
        if (c == '"') return true;
        if (uc < 0x20u) return false;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (i >= s.size()) return false;
        const char e = s[i++];
        switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!parse_hex4(s, i, cp)) return false;
                if (cp >= 0xDC00u && cp <= 0xDFFFu) return false;   // lone low surrogate
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') return false;
                    size_t j = i + 2;
                    uint32_t lo = 0;
                    if (!parse_hex4(s, j, lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                    i = j;
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                }
                append_utf8(cp, out);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

bool parse_json_int(const std::string& s, size_t& i, int64_t& out) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    const size_t start = i;
    if (s[i] == '-') ++i;
    if (i >= s.size() || !std::isdigit((unsigned char) s[i])) return false;
    while (i < s.size() && std::isdigit((unsigned char) s[i])) ++i;
    int64_t v = 0;
    const auto res = std::from_chars(s.data() + start, s.data() + i, v);
    if (res.ec != std::errc() || res.ptr != s.data() + i) return false;
    out = v;
    return true;
}

// Character classification helpers matching DEEPSEEK3_PATTERNS on ASCII + Unicode.
inline bool is_digit_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u) ||
           (cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u);
}
inline bool is_ascii_alpha(uint32_t cp) { return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'); }
inline bool is_ascii_punct_alt1(uint32_t cp) {
    return (cp >= '!' && cp <= '/') || (cp >= ':' && cp <= '@') || (cp >= '[' && cp <= '`') ||
           (cp >= '{' && cp <= '~');
}
inline bool is_cjk_kana(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FA5u) || (cp >= 0x3040u && cp <= 0x309Fu) ||
           (cp >= 0x30A0u && cp <= 0x30FFu);
}
inline bool is_ws_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' || cp == 0x00A0u ||
           cp == 0x3000u;
}
inline bool is_mark_cp(uint32_t cp) {
    return (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}
inline bool is_letter_cp(uint32_t cp) {
    if (is_ascii_alpha(cp)) return true;
    if (cp < 0x80u) return false;
    if (cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) return true;
    if (cp >= 0x0370u && cp <= 0x052Fu) return true;
    if (cp >= 0x0590u && cp <= 0x05FFu) return true;   // Hebrew
    if (cp >= 0x0600u && cp <= 0x06FFu && !(cp >= 0x0660u && cp <= 0x0669u) && !(cp >= 0x06F0u && cp <= 0x06F9u))
        return true;                                    // Arabic
    if (cp >= 0x0750u && cp <= 0x077Fu) return true;
    if (cp >= 0x08A0u && cp <= 0x08FFu) return true;
    if (cp >= 0x0900u && cp <= 0x0D7Fu) return true;   // Indic
    if (cp >= 0x0E00u && cp <= 0x0E7Fu) return true;   // Thai
    if (cp >= 0x1100u && cp <= 0x11FFu) return true;   // Hangul Jamo
    if (cp >= 0x1E00u && cp <= 0x1FFFu) return true;
    if (cp >= 0xAC00u && cp <= 0xD7AFu) return true;   // Hangul Syllables
    return false;
}
inline bool is_letter_or_mark_cp(uint32_t cp) { return is_letter_cp(cp) || is_mark_cp(cp); }
inline bool is_punct_or_sym_cp(uint32_t cp) {
    if (is_ascii_punct_alt1(cp)) return true;
    if (cp < 0x80u) return false;
    if (is_digit_cp(cp) || is_ws_cp(cp)) return false;
    if (cp == 0x00D7u || cp == 0x00F7u) return true;
    if (cp >= 0x00A1u && cp <= 0x00BFu) return true;
    if (cp >= 0x2000u && cp <= 0x2BFFu && !(cp >= 0x20D0u && cp <= 0x20FFu)) return true;
    if (cp >= 0x3001u && cp <= 0x303Fu) return true;
    if (cp >= 0xFF01u && cp <= 0xFFEFu) return true;
    if (cp >= 0x1F000u && cp <= 0x1FAFFu) return true;   // Emoji & symbols
    return false;
}

struct CpSpan {
    uint32_t cp;
    size_t off;
    size_t len;
};

std::vector<CpSpan> decode_cps(const std::string& s) {
    std::vector<CpSpan> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const size_t start = i;
        const uint32_t cp = next_cp(s, i);
        out.push_back({cp, start, i - start});
    }
    return out;
}

// Stage 3 of DEEPSEEK3_PATTERNS on a single non-digit, non-CJK segment.
void split_stage3(const std::string& seg, std::vector<std::string>& pieces) {
    const auto cps = decode_cps(seg);
    const size_t n = cps.size();
    auto emit = [&](size_t a, size_t b) {
        if (b <= a) return;
        const size_t off0 = cps[a].off;
        const size_t off1 = cps[b - 1].off + cps[b - 1].len;
        pieces.push_back(seg.substr(off0, off1 - off0));
    };

    size_t i = 0;
    while (i < n) {
        const uint32_t c0 = cps[i].cp;

        // Alt 1: [ASCII punct][A-Za-z]+
        if (is_ascii_punct_alt1(c0) && i + 1 < n && is_ascii_alpha(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < n && is_ascii_alpha(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        if (is_letter_or_mark_cp(c0)) {
            size_t j = i + 1;
            while (j < n && is_letter_or_mark_cp(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }
        if (c0 != '\r' && c0 != '\n' && !is_letter_cp(c0) && !is_punct_or_sym_cp(c0) &&
            i + 1 < n && is_letter_or_mark_cp(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < n && is_letter_or_mark_cp(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // Alt 3:  ?[\p{P}\p{S}]+[\r\n]*
        if (is_punct_or_sym_cp(c0) || (c0 == ' ' && i + 1 < n && is_punct_or_sym_cp(cps[i + 1].cp))) {
            size_t j = (c0 == ' ') ? i + 2 : i + 1;
            while (j < n && is_punct_or_sym_cp(cps[j].cp)) ++j;
            while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // Alt 4: \s*[\r\n]+
        if (is_ws_cp(c0)) {
            size_t j = i;
            size_t last_nl = SIZE_MAX;
            while (j < n && is_ws_cp(cps[j].cp)) {
                if (cps[j].cp == '\r' || cps[j].cp == '\n') last_nl = j;
                ++j;
            }
            if (last_nl != SIZE_MAX) {
                emit(i, last_nl + 1);
                i = last_nl + 1;
                continue;
            }
            // Alt 5: \s+(?!\S)
            if (j < n && j - i > 1) {
                emit(i, j - 1);
                i = j - 1;
                continue;
            }
            // Alt 6: \s+
            emit(i, j);
            i = j;
            continue;
        }

        // Unmatched character (passes through as its own isolated piece)
        emit(i, i + 1);
        ++i;
    }
}

// Complete 3-stage Isolated pre-tokenizer matching DEEPSEEK3_PATTERNS.
std::vector<std::string> pretokenize_deepseek3(const std::string& text) {
    struct Seg {
        std::string text;
        bool locked;
    };
    // Stage 1: isolate \p{N}{1,3}
    std::vector<Seg> s1;
    {
        const auto cps = decode_cps(text);
        size_t i = 0, plain_start = 0;
        while (i < cps.size()) {
            if (is_digit_cp(cps[i].cp)) {
                if (i > plain_start) {
                    const size_t o0 = cps[plain_start].off;
                    const size_t o1 = cps[i - 1].off + cps[i - 1].len;
                    s1.push_back({text.substr(o0, o1 - o0), false});
                }
                size_t j = i;
                while (j < cps.size() && is_digit_cp(cps[j].cp) && (j - i) < 3) ++j;
                const size_t o0 = cps[i].off;
                const size_t o1 = cps[j - 1].off + cps[j - 1].len;
                s1.push_back({text.substr(o0, o1 - o0), true});
                i = j;
                plain_start = i;
            } else {
                ++i;
            }
        }
        if (plain_start < cps.size()) {
            const size_t o0 = cps[plain_start].off;
            s1.push_back({text.substr(o0), false});
        }
    }

    // Stage 2: isolate CJK/kana runs in unlocked segments
    std::vector<Seg> s2;
    for (const Seg& seg : s1) {
        if (seg.locked) {
            s2.push_back(seg);
            continue;
        }
        const auto cps = decode_cps(seg.text);
        size_t i = 0, plain_start = 0;
        while (i < cps.size()) {
            if (is_cjk_kana(cps[i].cp)) {
                if (i > plain_start) {
                    const size_t o0 = cps[plain_start].off;
                    const size_t o1 = cps[i - 1].off + cps[i - 1].len;
                    s2.push_back({seg.text.substr(o0, o1 - o0), false});
                }
                size_t j = i + 1;
                while (j < cps.size() && is_cjk_kana(cps[j].cp)) ++j;
                const size_t o0 = cps[i].off;
                const size_t o1 = cps[j - 1].off + cps[j - 1].len;
                s2.push_back({seg.text.substr(o0, o1 - o0), true});
                i = j;
                plain_start = i;
            } else {
                ++i;
            }
        }
        if (plain_start < cps.size()) {
            const size_t o0 = cps[plain_start].off;
            s2.push_back({seg.text.substr(o0), false});
        }
    }

    // Stage 3: word/punct/whitespace split on unlocked segments
    std::vector<std::string> out;
    for (const Seg& seg : s2) {
        if (seg.locked) out.push_back(seg.text);
        else split_stage3(seg.text, out);
    }
    return out;
}

std::string merge_key(const std::string& a, const std::string& b) {
    std::string k;
    k.reserve(a.size() + 1 + b.size());
    k.append(a);
    k.push_back('\0');
    k.append(b);
    return k;
}

}  // namespace

bool BpeTokenizer::load(const std::string& tok_dir, std::string& err) {
    namespace fs = std::filesystem;
    id_to_piece_.clear();
    id_is_special_.clear();
    token_to_id_.clear();
    merges_.clear();

    std::string tmp_byte_to_sym[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;
    build_gpt2_byte_tables(tmp_byte_to_sym, cp_to_byte);

    const fs::path vpath = fs::path(tok_dir) / "vocab.json";
    const fs::path mpath = fs::path(tok_dir) / "merges.txt";
    const fs::path tpath = fs::path(tok_dir) / "token_type.json";

    // 1. Parse vocab.json: { "token_str": id, ... }
    std::string vraw;
    {
        std::ifstream f(vpath, std::ios::binary);
        if (!f) {
            err = "bpe_tokenizer: cannot open " + vpath.string();
            return false;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        vraw = ss.str();
    }

    std::vector<std::pair<std::string, int32_t>> entries;
    entries.reserve(131072);
    int32_t max_id = -1;
    size_t i = 0;
    skip_ws(vraw, i);
    if (i >= vraw.size() || vraw[i] != '{') {
        err = "bpe_tokenizer: vocab.json does not start with '{'";
        return false;
    }
    ++i;
    bool closed = false;
    while (i < vraw.size()) {
        skip_ws(vraw, i);
        if (i < vraw.size() && vraw[i] == '}') {
            ++i;
            closed = true;
            break;
        }
        std::string key;
        if (!parse_json_string(vraw, i, key)) {
            err = "bpe_tokenizer: malformed string in vocab.json";
            return false;
        }
        skip_ws(vraw, i);
        if (i >= vraw.size() || vraw[i] != ':') {
            err = "bpe_tokenizer: expected ':' in vocab.json";
            return false;
        }
        ++i;
        int64_t id64 = -1;
        if (!parse_json_int(vraw, i, id64) || id64 < 0 || id64 > 2000000) {
            err = "bpe_tokenizer: invalid token id in vocab.json";
            return false;
        }
        const int32_t id = (int32_t) id64;
        if (id > max_id) max_id = id;
        entries.emplace_back(std::move(key), id);
        skip_ws(vraw, i);
        if (i < vraw.size() && vraw[i] == ',') {
            ++i;
        } else if (i < vraw.size() && vraw[i] == '}') {
            ++i;
            closed = true;
            break;
        } else {
            err = "bpe_tokenizer: expected ',' or '}' in vocab.json";
            return false;
        }
    }
    skip_ws(vraw, i);
    if (!closed || i != vraw.size() || max_id < 0) {
        err = "bpe_tokenizer: empty or truncated vocab.json";
        return false;
    }

    const size_t n_vocab = (size_t) max_id + 1;
    std::vector<std::string> tmp_id_to_piece(n_vocab);
    std::vector<uint8_t> tmp_id_is_special(n_vocab, 0);
    std::vector<uint8_t> seen_id(n_vocab, 0);
    std::unordered_map<std::string, int32_t> tmp_token_to_id;
    tmp_token_to_id.reserve(entries.size() * 2);

    // Optional token_type.json: array of ints (3 = control/special, 4 = user-defined special).
    std::error_code ec;
    if (fs::is_regular_file(tpath, ec) && !ec) {
        std::ifstream tf(tpath, std::ios::binary);
        if (tf) {
            std::ostringstream ss;
            ss << tf.rdbuf();
            const std::string traw = ss.str();
            size_t ti = 0;
            skip_ws(traw, ti);
            if (ti < traw.size() && traw[ti] == '[') {
                ++ti;
                size_t idx = 0;
                while (ti < traw.size() && idx < n_vocab) {
                    skip_ws(traw, ti);
                    if (ti < traw.size() && traw[ti] == ']') break;
                    int64_t tt = 1;
                    if (!parse_json_int(traw, ti, tt)) break;
                    if (tt == 3 || tt == 4) tmp_id_is_special[idx] = 1;
                    ++idx;
                    skip_ws(traw, ti);
                    if (ti < traw.size() && traw[ti] == ',') ++ti;
                }
            }
        }
    }

    for (auto& [sym, id] : entries) {
        if (seen_id[(size_t) id]) {
            err = "bpe_tokenizer: duplicate token id in vocab.json";
            return false;
        }
        seen_id[(size_t) id] = 1;
        if (!tmp_id_is_special[(size_t) id]) {
            std::string raw;
            raw.reserve(sym.size());
            bool all_mapped = true;
            size_t p = 0;
            while (p < sym.size()) {
                const uint32_t cp = next_cp(sym, p);
                auto it = cp_to_byte.find(cp);
                if (it != cp_to_byte.end()) {
                    raw.push_back((char) it->second);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            if (all_mapped) {
                tmp_id_to_piece[(size_t) id] = std::move(raw);
                if (!tmp_token_to_id.emplace(sym, id).second) {
                    err = "bpe_tokenizer: duplicate token key in vocab.json";
                    return false;
                }
            } else {
                // Non-byte-mapped token (e.g. special marker without token_type.json)
                tmp_id_is_special[(size_t) id] = 1;
            }
        }
    }

    // 2. Parse merges.txt: "<left> <right>\n"
    std::unordered_map<std::string, int32_t> tmp_merges;
    {
        std::ifstream mf(mpath);
        if (!mf) {
            err = "bpe_tokenizer: cannot open " + mpath.string();
            return false;
        }
        std::string line;
        int32_t rank = 0;
        tmp_merges.reserve(262144);
        while (std::getline(mf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (rank == 0 && line.rfind("#version", 0) == 0) continue;
            const size_t sp = line.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size() ||
                line.find(' ', sp + 1) != std::string::npos) {
                err = "bpe_tokenizer: malformed merge line in merges.txt";
                return false;
            }
            tmp_merges.emplace(merge_key(line.substr(0, sp), line.substr(sp + 1)), rank++);
        }
    }

    // Publish atomically only after all files succeed
    for (int b = 0; b < 256; ++b) byte_to_sym_[b] = std::move(tmp_byte_to_sym[b]);
    id_to_piece_ = std::move(tmp_id_to_piece);
    id_is_special_ = std::move(tmp_id_is_special);
    token_to_id_ = std::move(tmp_token_to_id);
    merges_ = std::move(tmp_merges);
    return true;
}

std::string BpeTokenizer::token_to_piece(int32_t id) const {
    if (id < 0 || (size_t) id >= id_to_piece_.size() || id_is_special_[(size_t) id]) return {};
    return id_to_piece_[(size_t) id];
}

void BpeTokenizer::encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    std::vector<std::string> syms;
    syms.reserve(piece.size());
    for (unsigned char b : piece) syms.push_back(byte_to_sym_[b]);

    while (syms.size() >= 2) {
        int32_t best_rank = INT_MAX;
        size_t best_pos = SIZE_MAX;
        for (size_t k = 0; k + 1 < syms.size(); ++k) {
            auto it = merges_.find(merge_key(syms[k], syms[k + 1]));
            if (it != merges_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = k;
            }
        }
        if (best_pos == SIZE_MAX) break;
        const std::string a = syms[best_pos];
        const std::string b = syms[best_pos + 1];
        const std::string ab = a + b;
        std::vector<std::string> next;
        next.reserve(syms.size());
        size_t k = 0;
        while (k < syms.size()) {
            if (k + 1 < syms.size() && syms[k] == a && syms[k + 1] == b) {
                next.push_back(ab);
                k += 2;
            } else {
                next.push_back(std::move(syms[k]));
                ++k;
            }
        }
        syms.swap(next);
    }

    for (const std::string& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else {
            // Fallback symbol-by-symbol (s is already in GPT-2 byte-mapped UTF-8 symbol space)
            size_t p = 0;
            while (p < s.size()) {
                const size_t p0 = p;
                next_cp(s, p);
                auto bit = token_to_id_.find(s.substr(p0, p - p0));
                if (bit != token_to_id_.end()) out.push_back(bit->second);
            }
        }
    }
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    if (text.empty() || !loaded()) return out;
    const auto pieces = pretokenize_deepseek3(text);
    out.reserve(pieces.size() * 2);
    for (const std::string& p : pieces) encode_piece(p, out);
    return out;
}

}  // namespace maya::spec

#pragma once

// src/ds4/ds4_prefix_store.hpp - Hardened NVMe persistence for MAYA_DS4_PREFIX_KEEP shared starts.
// Modeled on Chinook FSB1 v2 (PR #42):
//   - 128-bit content checksum (FNV-1a 64-bit + splitmix64-chained 64-bit) over the .bin payload
//   - Model slot_id + ablation projection identity + exact token IDs + byte size in .pmeta with leading/trailing magic
//   - Atomic .tmp -> rename writes with free-space guard (8 GiB floor) and LRU disk budget trimming
//   - Lazy metadata-only startup scan (0 B startup RAM); verifies 128-bit digest on restore and removes bad files cleanly

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

struct PrefixDigest {
    uint64_t fnv = 0;
    uint64_t mix = 0;
    bool operator==(const PrefixDigest& o) const { return fnv == o.fnv && mix == o.mix; }
    bool operator!=(const PrefixDigest& o) const { return !(*this == o); }
};

inline PrefixDigest prefix_digest_bytes(const uint8_t* data, size_t n) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9E3779B97F4A7C15ULL ^ (uint64_t) n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        for (int b = 0; b < 8; ++b) w |= (uint64_t) data[i + (size_t) b] << (8 * b);
        for (int b = 0; b < 8; ++b) {
            h1 ^= data[i + (size_t) b];
            h1 *= 1099511628211ULL;
        }
        uint64_t z = h2 ^ (w + 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        h2 = z ^ (z >> 31);
    }
    for (; i < n; ++i) {
        h1 ^= data[i];
        h1 *= 1099511628211ULL;
        uint64_t z = h2 ^ ((uint64_t) data[i] + 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h2 = z ^ (z >> 27);
    }
    return {h1, h2};
}

constexpr uint64_t kPrefixMetaMagic = 0x4D50524632564453ULL;   // "SDV2FPRM"
constexpr uint32_t kPrefixMetaVersion = 1;

struct PrefixDiskMeta {
    std::string bin_path;
    std::string abl;
    std::vector<int32_t> tokens;
    uint64_t bytes = 0;
    PrefixDigest digest{};
    std::filesystem::file_time_type mtime{};
};

inline std::string prefix_meta_of(const std::string& bin_path) {
    return bin_path.size() >= 4 ? bin_path.substr(0, bin_path.size() - 4) + ".pmeta" : bin_path + ".pmeta";
}

inline bool prefix_meta_write(const std::string& meta_path, const std::string& slot_id, const std::string& abl,
                              const std::vector<int32_t>& tokens, uint64_t bytes, PrefixDigest dg) {
    namespace fs = std::filesystem;
    const std::string tmp = meta_path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint64_t m = kPrefixMetaMagic;
        const uint32_t ver = kPrefixMetaVersion;
        const uint32_t pad = 0;
        const uint64_t sid_len = slot_id.size();
        const uint64_t abl_len = abl.size();
        const uint64_t ntok = tokens.size();
        f.write((const char*) &m, 8);
        f.write((const char*) &ver, 4);
        f.write((const char*) &pad, 4);
        f.write((const char*) &sid_len, 8);
        if (sid_len > 0) f.write(slot_id.data(), (std::streamsize) sid_len);
        f.write((const char*) &abl_len, 8);
        if (abl_len > 0) f.write(abl.data(), (std::streamsize) abl_len);
        f.write((const char*) &bytes, 8);
        f.write((const char*) &dg.fnv, 8);
        f.write((const char*) &dg.mix, 8);
        f.write((const char*) &ntok, 8);
        if (ntok > 0) f.write((const char*) tokens.data(), (std::streamsize) (ntok * sizeof(int32_t)));
        f.write((const char*) &m, 8);
        f.flush();
        if (!f) {
            std::error_code ec;
            fs::remove(tmp, ec);
            return false;
        }
    }
    std::error_code ec;
    fs::rename(tmp, meta_path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

inline bool prefix_meta_read(const std::string& meta_path, const std::string& expected_slot_id,
                             uint64_t max_tokens, PrefixDiskMeta& out) {
    std::ifstream f(meta_path, std::ios::binary);
    if (!f) return false;
    uint64_t m0 = 0, m1 = 0, sid_len = 0, abl_len = 0, ntok = 0;
    uint32_t ver = 0, pad = 0;
    if (!f.read((char*) &m0, 8) || m0 != kPrefixMetaMagic) return false;
    if (!f.read((char*) &ver, 4) || !f.read((char*) &pad, 4) || ver != kPrefixMetaVersion) return false;
    if (!f.read((char*) &sid_len, 8) || sid_len != expected_slot_id.size() || sid_len > 4096) return false;
    std::string sid(sid_len, '\0');
    if (sid_len > 0 && !f.read(sid.data(), (std::streamsize) sid_len)) return false;
    if (sid != expected_slot_id) return false;
    if (!f.read((char*) &abl_len, 8) || abl_len > 256) return false;
    out.abl.assign(abl_len, '\0');
    if (abl_len > 0 && !f.read(out.abl.data(), (std::streamsize) abl_len)) return false;
    if (!f.read((char*) &out.bytes, 8) || out.bytes == 0) return false;
    if (!f.read((char*) &out.digest.fnv, 8) || !f.read((char*) &out.digest.mix, 8)) return false;
    if (!f.read((char*) &ntok, 8) || ntok == 0 || ntok > max_tokens) return false;
    out.tokens.resize(ntok);
    if (!f.read((char*) out.tokens.data(), (std::streamsize) (ntok * sizeof(int32_t)))) return false;
    if (!f.read((char*) &m1, 8) || m1 != kPrefixMetaMagic) return false;
    return true;
}

inline bool prefix_disk_write(const std::filesystem::path& dir, uint64_t& seq, const std::string& slot_id,
                              const std::string& abl, const std::vector<int32_t>& tokens,
                              const std::vector<uint8_t>& data, uint64_t min_free_bytes, std::string& out_bin_path,
                              PrefixDigest& out_digest, std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto sp = fs::space(dir, ec);
    if (!ec && min_free_bytes > 0 && sp.available < min_free_bytes) {
        err = "free disk space below guard";
        return false;
    }
    const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::system_clock::now().time_since_epoch()).count();
    const std::string bin_path =
        (dir / ("prefix-" + std::to_string(stamp) + "-" + std::to_string(++seq) + ".bin")).string();
    const std::string tmp = bin_path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            err = "cannot open " + tmp;
            return false;
        }
        f.write((const char*) data.data(), (std::streamsize) data.size());
        f.flush();
        if (!f) {
            fs::remove(tmp, ec);
            err = "write failed for " + tmp;
            return false;
        }
    }
    fs::rename(tmp, bin_path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        err = "rename failed for " + bin_path;
        return false;
    }
    const PrefixDigest dg = prefix_digest_bytes(data.data(), data.size());
    const std::string mpath = prefix_meta_of(bin_path);
    if (!prefix_meta_write(mpath, slot_id, abl, tokens, data.size(), dg)) {
        fs::remove(bin_path, ec);
        err = "meta write failed for " + mpath;
        return false;
    }
    out_bin_path = bin_path;
    out_digest = dg;
    return true;
}

inline bool prefix_disk_read_verified(const std::string& bin_path, uint64_t expected_bytes,
                                      PrefixDigest expected_digest, std::vector<uint8_t>& out_data,
                                      std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const uint64_t have = fs::exists(bin_path, ec) ? (uint64_t) fs::file_size(bin_path, ec) : 0;
    if (ec || have != expected_bytes || have == 0) {
        err = "size mismatch on disk";
        return false;
    }
    out_data.resize((size_t) have);
    std::ifstream f(bin_path, std::ios::binary);
    if (!f || !f.read((char*) out_data.data(), (std::streamsize) have)) {
        out_data.clear();
        err = "read failed";
        return false;
    }
    const PrefixDigest got = prefix_digest_bytes(out_data.data(), out_data.size());
    if (got != expected_digest) {
        out_data.clear();
        err = "128-bit checksum mismatch";
        return false;
    }
    return true;
}

inline void prefix_disk_remove(const std::string& bin_path) {
    if (bin_path.empty()) return;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::remove(bin_path, ec);
    fs::remove(prefix_meta_of(bin_path), ec);
}

inline std::vector<PrefixDiskMeta> prefix_disk_scan(const std::filesystem::path& dir,
                                                    const std::string& expected_slot_id, uint64_t max_tokens,
                                                    double max_age_days, size_t& refused_out) {
    namespace fs = std::filesystem;
    std::vector<PrefixDiskMeta> found;
    refused_out = 0;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return found;

    const auto now_ft = fs::file_time_type::clock::now();
    for (const auto& de : fs::directory_iterator(dir, ec)) {
        const std::string fn = de.path().filename().string();
        if (fn.rfind("prefix-", 0) != 0) continue;
        const std::string p = de.path().string();
        const bool is_bin = fn.size() > 11 && fn.compare(fn.size() - 4, 4, ".bin") == 0;
        const bool is_meta = fn.size() > 13 && fn.compare(fn.size() - 6, 6, ".pmeta") == 0;
        if (!is_bin && !is_meta) {
            fs::remove(de.path(), ec);   // stale .tmp
            continue;
        }
        if (!is_meta) continue;
        const std::string bin = p.substr(0, p.size() - 6) + ".bin";
        PrefixDiskMeta meta;
        meta.bin_path = bin;
        meta.mtime = fs::last_write_time(de.path(), ec);
        const double age_days = ec ? 1e9 : std::chrono::duration<double>(now_ft - meta.mtime).count() / 86400.0;
        const uint64_t have = fs::exists(bin, ec) ? (uint64_t) fs::file_size(bin, ec) : 0;
        if (prefix_meta_read(p, expected_slot_id, max_tokens, meta) && have == meta.bytes && age_days <= max_age_days) {
            found.push_back(std::move(meta));
        } else {
            ++refused_out;
            fs::remove(p, ec);
            fs::remove(bin, ec);
        }
    }
    // Remove orphaned prefix-*.bin without a .pmeta
    for (const auto& de : fs::directory_iterator(dir, ec)) {
        const std::string fn = de.path().filename().string();
        if (fn.rfind("prefix-", 0) == 0 && fn.size() > 11 && fn.compare(fn.size() - 4, 4, ".bin") == 0 &&
            !fs::exists(prefix_meta_of(de.path().string()), ec)) {
            fs::remove(de.path(), ec);
        }
    }
    std::sort(found.begin(), found.end(), [](const PrefixDiskMeta& a, const PrefixDiskMeta& b) {
        return a.mtime < b.mtime;
    });
    return found;
}

}  // namespace maya::ds4

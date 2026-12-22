#pragma once

// src/ds4/ds4_prefix_store.hpp - Hardened NVMe persistence for MAYA_DS4_PREFIX_KEEP shared starts.
// Modeled on Chinook FSB1 v2 (PR #42):
//   - 128-bit content checksum (FNV-1a 64-bit + splitmix64-chained 64-bit) over the .bin payload
//   - 128-bit metadata digest binding slot_id, ablation key, byte size, payload digest, and exact token IDs
//   - Exclusive O_CREAT|O_EXCL .tmp writes (0600) -> atomic rename with free-space guard (8 GiB floor)
//   - Strict generated-filename matching (prefix-<ms>-<pid>-<seq>.{bin,pmeta}) and grace-period stale cleanup
//   - Lazy metadata-only startup scan (0 B startup RAM); bounded restore allocation and mtime refresh on hit

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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
constexpr uint32_t kPrefixMetaVersion = 2;
constexpr size_t kPrefixMaxSlotId = 4096;
constexpr size_t kPrefixMaxAbl = 256;
constexpr uint64_t kPrefixHardMaxTokens = 1ULL << 24;

inline void prefix_buf_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int b = 0; b < 4; ++b) buf.push_back((uint8_t) ((v >> (8 * b)) & 0xFFu));
}

inline void prefix_buf_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int b = 0; b < 8; ++b) buf.push_back((uint8_t) ((v >> (8 * b)) & 0xFFu));
}

inline PrefixDigest prefix_meta_digest(const std::string& slot_id, const std::string& abl, uint64_t bytes,
                                       PrefixDigest payload_dg, const std::vector<int32_t>& tokens) {
    std::vector<uint8_t> buf;
    buf.reserve(64 + slot_id.size() + abl.size() + tokens.size() * 4);
    prefix_buf_u64(buf, kPrefixMetaMagic);
    prefix_buf_u32(buf, kPrefixMetaVersion);
    prefix_buf_u64(buf, slot_id.size());
    buf.insert(buf.end(), slot_id.begin(), slot_id.end());
    prefix_buf_u64(buf, abl.size());
    buf.insert(buf.end(), abl.begin(), abl.end());
    prefix_buf_u64(buf, bytes);
    prefix_buf_u64(buf, payload_dg.fnv);
    prefix_buf_u64(buf, payload_dg.mix);
    prefix_buf_u64(buf, tokens.size());
    for (int32_t tk : tokens) prefix_buf_u32(buf, (uint32_t) tk);
    return prefix_digest_bytes(buf.data(), buf.size());
}

inline bool prefix_write_file_excl(const std::string& path, const uint8_t* data, size_t n) {
#if defined(_WIN32)
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (n > 0) f.write((const char*) data, (std::streamsize) n);
    f.flush();
    return (bool) f;
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::write(fd, data + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(path.c_str());
            return false;
        }
        off += (size_t) w;
    }
    if (::close(fd) != 0) {
        ::unlink(path.c_str());
        return false;
    }
    return true;
#endif
}

inline uint64_t prefix_pid() {
#if defined(_WIN32)
    return (uint64_t) _getpid();
#else
    return (uint64_t) ::getpid();
#endif
}

// Strict filename grammar: prefix-<digits>-<digits>-<digits>
inline bool prefix_is_valid_stem(const std::string& stem) {
    if (stem.rfind("prefix-", 0) != 0) return false;
    size_t pos = 7;
    for (int part = 0; part < 3; ++part) {
        if (part > 0) {
            if (pos >= stem.size() || stem[pos] != '-') return false;
            ++pos;
        }
        const size_t start = pos;
        while (pos < stem.size() && std::isdigit((unsigned char) stem[pos])) ++pos;
        if (pos == start) return false;
    }
    return pos == stem.size();
}

enum class PrefixFileKind { other, bin, meta, tmp };

inline PrefixFileKind prefix_classify_filename(const std::string& fn) {
    auto ends = [&](const char* sfx) {
        const size_t n = std::strlen(sfx);
        return fn.size() > n && fn.compare(fn.size() - n, n, sfx) == 0;
    };
    if (ends(".bin")) {
        return prefix_is_valid_stem(fn.substr(0, fn.size() - 4)) ? PrefixFileKind::bin : PrefixFileKind::other;
    }
    if (ends(".pmeta")) {
        return prefix_is_valid_stem(fn.substr(0, fn.size() - 6)) ? PrefixFileKind::meta : PrefixFileKind::other;
    }
    if (ends(".bin.tmp")) {
        return prefix_is_valid_stem(fn.substr(0, fn.size() - 8)) ? PrefixFileKind::tmp : PrefixFileKind::other;
    }
    if (ends(".pmeta.tmp")) {
        return prefix_is_valid_stem(fn.substr(0, fn.size() - 10)) ? PrefixFileKind::tmp : PrefixFileKind::other;
    }
    return PrefixFileKind::other;
}

struct PrefixDiskMeta {
    std::string bin_path;
    std::string abl;
    std::vector<int32_t> tokens;
    uint64_t bytes = 0;
    PrefixDigest digest{};
    std::filesystem::file_time_type mtime{};
};

inline std::string prefix_meta_of(const std::string& bin_path) {
    if (bin_path.size() >= 4 && bin_path.compare(bin_path.size() - 4, 4, ".bin") == 0) {
        return bin_path.substr(0, bin_path.size() - 4) + ".pmeta";
    }
    return bin_path + ".pmeta";
}

inline bool prefix_meta_write(const std::string& meta_path, const std::string& slot_id, const std::string& abl,
                              const std::vector<int32_t>& tokens, uint64_t bytes, PrefixDigest dg) {
    if (slot_id.size() > kPrefixMaxSlotId || abl.size() > kPrefixMaxAbl || bytes == 0 || tokens.empty() ||
        tokens.size() > kPrefixHardMaxTokens) {
        return false;
    }
    namespace fs = std::filesystem;
    const PrefixDigest mdg = prefix_meta_digest(slot_id, abl, bytes, dg, tokens);
    std::vector<uint8_t> raw;
    raw.reserve(80 + slot_id.size() + abl.size() + tokens.size() * 4);
    prefix_buf_u64(raw, kPrefixMetaMagic);
    prefix_buf_u32(raw, kPrefixMetaVersion);
    prefix_buf_u32(raw, 0u);
    prefix_buf_u64(raw, slot_id.size());
    raw.insert(raw.end(), slot_id.begin(), slot_id.end());
    prefix_buf_u64(raw, abl.size());
    raw.insert(raw.end(), abl.begin(), abl.end());
    prefix_buf_u64(raw, bytes);
    prefix_buf_u64(raw, dg.fnv);
    prefix_buf_u64(raw, dg.mix);
    prefix_buf_u64(raw, tokens.size());
    for (int32_t tk : tokens) prefix_buf_u32(raw, (uint32_t) tk);
    prefix_buf_u64(raw, mdg.fnv);
    prefix_buf_u64(raw, mdg.mix);
    prefix_buf_u64(raw, kPrefixMetaMagic);

    const std::string tmp = meta_path + ".tmp";
    if (!prefix_write_file_excl(tmp, raw.data(), raw.size())) return false;
    std::error_code ec;
    fs::rename(tmp, meta_path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

inline bool prefix_meta_read(const std::string& meta_path, const std::string& expected_slot_id,
                             uint64_t max_tokens, PrefixDiskMeta& out, uint64_t max_bytes = UINT64_MAX,
                             bool* foreign_slot = nullptr) {
    if (foreign_slot) *foreign_slot = false;
    std::ifstream f(meta_path, std::ios::binary);
    if (!f) return false;
    uint64_t m0 = 0, m1 = 0, sid_len = 0, abl_len = 0, ntok = 0;
    uint32_t ver = 0, pad = 0;
    PrefixDigest mdg_got{};
    const uint64_t tok_cap = std::min<uint64_t>(max_tokens, kPrefixHardMaxTokens);
    if (!f.read((char*) &m0, 8) || m0 != kPrefixMetaMagic) return false;
    if (!f.read((char*) &ver, 4) || !f.read((char*) &pad, 4) || ver != kPrefixMetaVersion || pad != 0) return false;
    if (!f.read((char*) &sid_len, 8) || sid_len > kPrefixMaxSlotId) return false;
    std::string sid(sid_len, '\0');
    if (sid_len > 0 && !f.read(sid.data(), (std::streamsize) sid_len)) return false;
    if (sid != expected_slot_id) {
        if (foreign_slot) *foreign_slot = true;
        return false;
    }
    if (!f.read((char*) &abl_len, 8) || abl_len > kPrefixMaxAbl) return false;
    std::string abl(abl_len, '\0');
    if (abl_len > 0 && !f.read(abl.data(), (std::streamsize) abl_len)) return false;
    uint64_t bytes = 0;
    PrefixDigest pdg{};
    if (!f.read((char*) &bytes, 8) || bytes == 0 || bytes > max_bytes) return false;
    if (!f.read((char*) &pdg.fnv, 8) || !f.read((char*) &pdg.mix, 8)) return false;
    if (!f.read((char*) &ntok, 8) || ntok == 0 || ntok > tok_cap) return false;
    std::vector<int32_t> toks((size_t) ntok);
    if (!f.read((char*) toks.data(), (std::streamsize) (ntok * sizeof(int32_t)))) return false;
    if (!f.read((char*) &mdg_got.fnv, 8) || !f.read((char*) &mdg_got.mix, 8)) return false;
    if (!f.read((char*) &m1, 8) || m1 != kPrefixMetaMagic) return false;
    char extra = 0;
    if (f.read(&extra, 1)) return false;   // reject trailing garbage
    if (mdg_got != prefix_meta_digest(sid, abl, bytes, pdg, toks)) return false;
    out.abl = std::move(abl);
    out.bytes = bytes;
    out.digest = pdg;
    out.tokens = std::move(toks);
    return true;
}

inline bool prefix_disk_write(const std::filesystem::path& dir, uint64_t& seq, const std::string& slot_id,
                              const std::string& abl, const std::vector<int32_t>& tokens,
                              const std::vector<uint8_t>& data, uint64_t min_free_bytes, std::string& out_bin_path,
                              PrefixDigest& out_digest, std::string& err) {
    if (slot_id.size() > kPrefixMaxSlotId || abl.size() > kPrefixMaxAbl || tokens.empty() ||
        tokens.size() > kPrefixHardMaxTokens || data.empty()) {
        err = "invalid prefix payload or metadata";
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto sp = fs::space(dir, ec);
    const uint64_t need_bytes = (uint64_t) data.size() + 128ULL + slot_id.size() + abl.size() + tokens.size() * 4ULL;
    if (ec) {
        err = "cannot query free disk space";
        return false;
    }
    if (sp.available < min_free_bytes || (sp.available - min_free_bytes) < need_bytes) {
        err = "free disk space below guard";
        return false;
    }
    const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::system_clock::now().time_since_epoch()).count();
    const uint64_t pid = prefix_pid();
    const std::string bin_path =
        (dir / ("prefix-" + std::to_string(stamp) + "-" + std::to_string(pid) + "-" + std::to_string(++seq) + ".bin"))
            .string();
    const std::string tmp = bin_path + ".tmp";
    if (!prefix_write_file_excl(tmp, data.data(), data.size())) {
        err = "cannot write " + tmp;
        return false;
    }
    const PrefixDigest dg = prefix_digest_bytes(data.data(), data.size());
    fs::rename(tmp, bin_path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        err = "rename failed for " + bin_path;
        return false;
    }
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
                                      std::string& err, uint64_t max_bytes = UINT64_MAX,
                                      bool* out_corrupt = nullptr) {
    if (out_corrupt) *out_corrupt = false;
    if (expected_bytes == 0 || expected_bytes > max_bytes || expected_bytes > (uint64_t) SIZE_MAX) {
        err = "prefix size exceeds cap";
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const bool reg = fs::is_regular_file(bin_path, ec);
    if (ec || !reg) {
        if (out_corrupt) *out_corrupt = !ec;
        err = "prefix file missing";
        return false;
    }
    const uint64_t have = (uint64_t) fs::file_size(bin_path, ec);
    if (ec) {
        err = "cannot stat prefix file";
        return false;
    }
    if (have != expected_bytes) {
        if (out_corrupt) *out_corrupt = true;
        err = "size mismatch on disk";
        return false;
    }
    try {
        out_data.resize((size_t) have);
    } catch (const std::bad_alloc&) {
        out_data.clear();
        err = "allocation failed";
        return false;
    }
    std::ifstream f(bin_path, std::ios::binary);
    if (!f || !f.read((char*) out_data.data(), (std::streamsize) have)) {
        out_data.clear();
        err = "read failed";
        return false;
    }
    const PrefixDigest got = prefix_digest_bytes(out_data.data(), out_data.size());
    if (got != expected_digest) {
        out_data.clear();
        if (out_corrupt) *out_corrupt = true;
        err = "128-bit checksum mismatch";
        return false;
    }
    return true;
}

inline void prefix_disk_touch(const std::string& bin_path) {
    if (bin_path.empty()) return;
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto now_ft = fs::file_time_type::clock::now();
    fs::last_write_time(prefix_meta_of(bin_path), now_ft, ec);
}

inline bool prefix_disk_remove(const std::string& bin_path) {
    if (bin_path.empty()) return true;
    namespace fs = std::filesystem;
    std::error_code ec1, ec2;
    fs::remove(bin_path, ec1);
    fs::remove(prefix_meta_of(bin_path), ec2);
    return !ec1 && !ec2;
}

inline std::vector<PrefixDiskMeta> prefix_disk_scan(const std::filesystem::path& dir,
                                                    const std::string& expected_slot_id, uint64_t max_tokens,
                                                    double max_age_days, size_t& refused_out,
                                                    uint64_t max_bytes = UINT64_MAX,
                                                    double stale_grace_sec = 60.0) {
    namespace fs = std::filesystem;
    std::vector<PrefixDiskMeta> found;
    refused_out = 0;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return found;

    const auto now_ft = fs::file_time_type::clock::now();
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (!it->is_regular_file(e2) || e2) continue;
        const std::string fn = it->path().filename().string();
        const PrefixFileKind kind = prefix_classify_filename(fn);
        if (kind == PrefixFileKind::other) continue;
        const std::string p = it->path().string();
        if (kind == PrefixFileKind::tmp) {
            const auto mt = fs::last_write_time(it->path(), e2);
            const double age_sec = e2 ? 0.0 : std::chrono::duration<double>(now_ft - mt).count();
            if (age_sec >= stale_grace_sec) fs::remove(it->path(), e2);
            continue;
        }
        if (kind != PrefixFileKind::meta) continue;
        const std::string bin = p.substr(0, p.size() - 6) + ".bin";
        PrefixDiskMeta meta;
        meta.bin_path = bin;
        meta.mtime = fs::last_write_time(it->path(), e2);
        const double age_days = e2 ? 1e9 : std::chrono::duration<double>(now_ft - meta.mtime).count() / 86400.0;
        std::error_code e_bin;
        const bool bin_ok = fs::is_regular_file(bin, e_bin) && !e_bin;
        const uint64_t have = bin_ok ? (uint64_t) fs::file_size(bin, e_bin) : 0;
        bool foreign_slot = false;
        if (bin_ok && !e_bin && prefix_meta_read(p, expected_slot_id, max_tokens, meta, max_bytes, &foreign_slot) &&
            have == meta.bytes && age_days <= max_age_days) {
            found.push_back(std::move(meta));
        } else if (foreign_slot) {
            // Preserve valid prefix entries owned by a different model sharing MAYA_DS4_PREFIX_DIR.
            continue;
        } else {
            ++refused_out;
            fs::remove(p, e2);
            fs::remove(bin, e2);
        }
    }
    // Remove orphaned cache-owned prefix-*.bin without a .pmeta once past grace period
    ec.clear();
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (!it->is_regular_file(e2) || e2) continue;
        const std::string fn = it->path().filename().string();
        if (prefix_classify_filename(fn) != PrefixFileKind::bin) continue;
        if (!fs::exists(prefix_meta_of(it->path().string()), e2) && !e2) {
            const auto mt = fs::last_write_time(it->path(), e2);
            const double age_sec = e2 ? 0.0 : std::chrono::duration<double>(now_ft - mt).count();
            if (age_sec >= stale_grace_sec) fs::remove(it->path(), e2);
        }
    }
    std::sort(found.begin(), found.end(), [](const PrefixDiskMeta& a, const PrefixDiskMeta& b) {
        return a.mtime < b.mtime;
    });
    return found;
}

}  // namespace maya::ds4

#include "ds4_prefix_store.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace maya::ds4;
namespace fs = std::filesystem;

static int g_fails = 0;
#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);                \
            ++g_fails;                                                                          \
        }                                                                                       \
    } while (0)

int main() {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp = fs::temp_directory_path() /
                         ("ds4_prefix_disk_test_" + std::to_string(prefix_pid()) + "_" + std::to_string(now_ns));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    uint64_t seq = 0;
    const std::string sid = "ds4-1214-iq1m-v1";
    const std::string abl = "refusal-dir-sha256-abc";
    const std::vector<int32_t> toks = {0, 100, 200, 300, 400, 500};
    std::vector<uint8_t> payload(65537);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = (uint8_t) ((i * 131 + 17) & 0xFFu);

    std::string bin_path, err;
    PrefixDigest dg{};
    CHECK(prefix_disk_write(tmp, seq, sid, abl, toks, payload, 0, bin_path, dg, err), "write valid prefix");
    CHECK(fs::exists(bin_path) && fs::exists(prefix_meta_of(bin_path)), "bin and pmeta exist");

    // 1. Scan & verified read match
    size_t refused = 0;
    auto found = prefix_disk_scan(tmp, sid, 524288, 7.0, refused);
    CHECK(found.size() == 1 && refused == 0, "scan finds 1 valid prefix");
    if (found.size() == 1) {
        CHECK(found[0].tokens == toks, "tokens roundtrip");
        CHECK(found[0].abl == abl, "ablation identity roundtrip");
        CHECK(found[0].bytes == payload.size(), "bytes roundtrip");
        CHECK(found[0].digest == dg, "digest roundtrip");
        std::vector<uint8_t> loaded;
        bool corrupt = false;
        CHECK(prefix_disk_read_verified(found[0].bin_path, found[0].bytes, found[0].digest, loaded, err, UINT64_MAX,
                                        &corrupt),
              "verified read succeeds");
        CHECK(!corrupt && loaded == payload, "payload bytes identical");

        // M7: Oversized cap rejected BEFORE allocation without marking corrupt
        std::vector<uint8_t> capped;
        CHECK(!prefix_disk_read_verified(found[0].bin_path, found[0].bytes, found[0].digest, capped, err, 1024,
                                         &corrupt),
              "oversized prefix rejected by max_bytes cap");
        CHECK(!corrupt && capped.empty(), "cap rejection is not corruption");
    }

    // 2. H3: Tampering with a token byte in .pmeta must fail metadata digest
    {
        const std::string mpath = prefix_meta_of(bin_path);
        std::vector<uint8_t> orig;
        {
            std::ifstream f(mpath, std::ios::binary);
            orig.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        std::vector<uint8_t> tampered = orig;
        // Flip a byte inside the token array (just before the 24-byte meta_digest + trailing magic)
        CHECK(tampered.size() > 32, "meta size large enough");
        tampered[tampered.size() - 28] ^= 0x01;
        {
            std::ofstream f(mpath, std::ios::binary | std::ios::trunc);
            f.write((const char*) tampered.data(), (std::streamsize) tampered.size());
        }
        PrefixDiskMeta mcheck;
        CHECK(!prefix_meta_read(mpath, sid, 524288, mcheck), "H3 tampered .pmeta rejected by metadata digest");
        // Restore original .pmeta
        {
            std::ofstream f(mpath, std::ios::binary | std::ios::trunc);
            f.write((const char*) orig.data(), (std::streamsize) orig.size());
        }
    }

    // 3. Bit-flip corruption in .bin must fail checksum verification and set corrupt=true
    {
        std::fstream f(bin_path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(12345);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(12345);
        f.write(&b, 1);
        f.flush();
    }
    {
        std::vector<uint8_t> bad;
        bool corrupt = false;
        CHECK(!prefix_disk_read_verified(bin_path, payload.size(), dg, bad, err, UINT64_MAX, &corrupt),
              "bit-flip rejected by 128-bit digest");
        CHECK(corrupt && bad.empty(), "rejected read marks corrupt and leaves buffer empty");
    }

    // 4. Wrong slot_id on scan must skip & preserve foreign model files, while corrupt metadata is removed
    {
        size_t ref2 = 0;
        auto f2 = prefix_disk_scan(tmp, "other-model-id", 524288, 7.0, ref2);
        CHECK(f2.empty() && ref2 == 0, "mismatched slot_id skipped without refusal");
        CHECK(fs::exists(bin_path) && fs::exists(prefix_meta_of(bin_path)), "foreign model files preserved");
        prefix_disk_remove(bin_path);
        CHECK(!fs::exists(bin_path) && !fs::exists(prefix_meta_of(bin_path)), "prefix_disk_remove cleans pair");

        std::ofstream(tmp / "prefix-888-1-1.bin") << "bad";
        std::ofstream(tmp / "prefix-888-1-1.pmeta") << "corrupt";
        size_t ref_bad = 0;
        auto fbad = prefix_disk_scan(tmp, sid, 524288, 7.0, ref_bad);
        CHECK(fbad.empty() && ref_bad == 1, "corrupt metadata refused and removed");
        CHECK(!fs::exists(tmp / "prefix-888-1-1.bin") && !fs::exists(tmp / "prefix-888-1-1.pmeta"),
              "corrupt files removed");
    }

    // 5. H4 & M8: Unrelated prefix-* files untouched; active .tmp / orphan respected during grace period;
    //    stale cache-owned .tmp and orphan .bin cleaned once past grace period
    {
        std::ofstream(tmp / "prefix-notes.txt") << "keep me";
        std::ofstream(tmp / "prefix-backup.json") << "{}";
        std::ofstream(tmp / "prefix-other-model.bin") << "keep me too";
        std::ofstream(tmp / "prefix-999-123-1.bin.tmp") << "partial";
        std::ofstream(tmp / "prefix-999-123-2.bin") << "orphan";

        // With 60s grace period, fresh cache temp/orphan files are left alone (active writer safety)
        size_t ref_grace = 0;
        auto fg = prefix_disk_scan(tmp, sid, 524288, 7.0, ref_grace, UINT64_MAX, 60.0);
        CHECK(fg.empty(), "no valid entries during grace scan");
        CHECK(fs::exists(tmp / "prefix-999-123-1.bin.tmp"), "fresh .tmp preserved during grace period");
        CHECK(fs::exists(tmp / "prefix-999-123-2.bin"), "fresh orphan .bin preserved during grace period");

        // With 0s grace period, cache-owned stale temp/orphan are removed, unrelated files survive
        size_t ref3 = 0;
        auto f3 = prefix_disk_scan(tmp, sid, 524288, 7.0, ref3, UINT64_MAX, 0.0);
        CHECK(f3.empty(), "no valid entries");
        CHECK(!fs::exists(tmp / "prefix-999-123-1.bin.tmp"), "stale cache .tmp removed");
        CHECK(!fs::exists(tmp / "prefix-999-123-2.bin"), "stale cache orphan .bin removed");
        CHECK(fs::exists(tmp / "prefix-notes.txt"), "H4 unrelated prefix-notes.txt untouched");
        CHECK(fs::exists(tmp / "prefix-backup.json"), "H4 unrelated prefix-backup.json untouched");
        CHECK(fs::exists(tmp / "prefix-other-model.bin"), "H4 unrelated prefix-other-model.bin untouched");
    }

    // 6. Write validation: empty payload/tokens or oversized slot_id rejected before writing
    {
        std::string bp2;
        PrefixDigest dg2{};
        std::vector<uint8_t> empty_data;
        CHECK(!prefix_disk_write(tmp, seq, sid, abl, toks, empty_data, 0, bp2, dg2, err), "empty payload rejected");
        CHECK(!prefix_disk_write(tmp, seq, std::string(5000, 'x'), abl, toks, payload, 0, bp2, dg2, err),
              "oversized slot_id rejected");
        CHECK(!prefix_disk_write(tmp, seq, sid, abl, toks, payload, UINT64_MAX - 16, bp2, dg2, err),
              "free-space guard rejects insufficient space");
    }

    fs::remove_all(tmp, ec);
    std::printf("%s\n", g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}

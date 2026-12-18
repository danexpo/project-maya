#include "ds4_prefix_store.hpp"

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
    const fs::path tmp = fs::temp_directory_path() / "ds4_prefix_disk_test_dir";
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
        CHECK(prefix_disk_read_verified(found[0].bin_path, found[0].bytes, found[0].digest, loaded, err),
              "verified read succeeds");
        CHECK(loaded == payload, "payload bytes identical");
    }

    // 2. Bit-flip corruption in .bin must fail checksum verification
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
        CHECK(!prefix_disk_read_verified(bin_path, payload.size(), dg, bad, err), "bit-flip rejected by 128-bit digest");
        CHECK(bad.empty(), "rejected read leaves buffer empty");
    }

    // 3. Wrong slot_id on scan must refuse & clean up
    {
        size_t ref2 = 0;
        auto f2 = prefix_disk_scan(tmp, "other-model-id", 524288, 7.0, ref2);
        CHECK(f2.empty() && ref2 == 1, "mismatched slot_id refused and removed");
        CHECK(!fs::exists(bin_path) && !fs::exists(prefix_meta_of(bin_path)), "refused files removed");
    }

    // 4. Stale .tmp and orphan .bin cleanup
    {
        std::ofstream(tmp / "prefix-999-1.bin.tmp") << "partial";
        std::ofstream(tmp / "prefix-999-2.bin") << "orphan";
        size_t ref3 = 0;
        auto f3 = prefix_disk_scan(tmp, sid, 524288, 7.0, ref3);
        CHECK(f3.empty(), "no valid entries");
        CHECK(!fs::exists(tmp / "prefix-999-1.bin.tmp"), "stale .tmp removed");
        CHECK(!fs::exists(tmp / "prefix-999-2.bin"), "orphan .bin removed");
    }

    fs::remove_all(tmp, ec);
    std::printf("%s\n", g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}

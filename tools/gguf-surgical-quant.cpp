#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <climits>
#include <string>
#include <vector>
#include <regex>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <omp.h>

#ifndef _WIN32
#include <unistd.h>
#include <limits.h>
#endif

// ============================================================================
// Standalone streaming SHA-256 (zero external dependencies)
// ============================================================================
struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  data[64];
    size_t   datalen;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void reset() {
        datalen = 0;
        bitlen  = 0;
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u; state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu; state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
    }

    Sha256() { reset(); }

    void transform() {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t m[64];
        for (int i = 0; i < 16; ++i) {
            m[i] = ((uint32_t)data[i*4] << 24) | ((uint32_t)data[i*4+1] << 16) |
                   ((uint32_t)data[i*4+2] << 8) | ((uint32_t)data[i*4+3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(m[i-15], 7) ^ rotr(m[i-15], 18) ^ (m[i-15] >> 3);
            uint32_t s1 = rotr(m[i-2], 17) ^ rotr(m[i-2], 19) ^ (m[i-2] >> 10);
            m[i] = m[i-16] + s0 + m[i-7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + k[i] + m[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * buf, size_t len) {
        size_t i = 0;
        if (datalen > 0) {
            while (i < len && datalen < 64) {
                data[datalen++] = buf[i++];
            }
            if (datalen == 64) {
                transform();
                bitlen += 512;
                datalen = 0;
            }
        }
        while (i + 64 <= len) {
            memcpy(data, buf + i, 64);
            transform();
            bitlen += 512;
            i += 64;
        }
        while (i < len) {
            data[datalen++] = buf[i++];
        }
    }

    std::string hex_digest() {
        uint64_t total_bits = bitlen + (uint64_t)datalen * 8;
        data[datalen++] = 0x80u;
        if (datalen > 56) {
            while (datalen < 64) data[datalen++] = 0;
            transform();
            datalen = 0;
        }
        while (datalen < 56) data[datalen++] = 0;
        for (int i = 7; i >= 0; --i) {
            data[datalen++] = (uint8_t)((total_bits >> (i * 8)) & 0xffu);
        }
        transform();
        char out[65];
        for (int i = 0; i < 8; ++i) {
            snprintf(out + i * 8, 9, "%08x", state[i]);
        }
        out[64] = '\0';
        return std::string(out);
    }
};

// ============================================================================
// Helpers & Structures
// ============================================================================
struct rule_t {
    std::regex re;
    ggml_type dst_type;
    std::string pattern;
};

struct donor_file_t {
    std::string path;
    gguf_context * ctx = nullptr;
    ggml_context * ml  = nullptr;
    FILE * fp = nullptr;
    size_t data_off = 0;
    std::unordered_map<std::string, int64_t> name_to_idx;

    bool open(const std::string & p) {
        path = p;
        gguf_init_params params_ml = { /*.no_alloc =*/ true, /*.ctx =*/ &ml };
        ctx = gguf_init_from_file(p.c_str(), params_ml);
        if (!ctx || !ml) {
            fprintf(stderr, "ERROR: Failed to open donor GGUF: %s\n", p.c_str());
            return false;
        }
        data_off = gguf_get_data_offset(ctx);
        int64_t nt = gguf_get_n_tensors(ctx);
        name_to_idx.reserve((size_t)nt * 2);
        for (int64_t i = 0; i < nt; ++i) {
            name_to_idx[gguf_get_tensor_name(ctx, i)] = i;
        }
        fp = fopen(p.c_str(), "rb");
        if (!fp) {
            fprintf(stderr, "ERROR: Failed to fopen donor GGUF: %s\n", p.c_str());
            return false;
        }
        return true;
    }

    bool has_tensor(const std::string & name) const {
        return name_to_idx.find(name) != name_to_idx.end();
    }

    ggml_tensor * get_tensor(const std::string & name) const {
        return ggml_get_tensor(ml, name.c_str());
    }

    size_t get_abs_offset(const std::string & name) const {
        auto it = name_to_idx.find(name);
        return data_off + gguf_get_tensor_offset(ctx, it->second);
    }

    void close() {
        if (fp)  { fclose(fp); fp = nullptr; }
        if (ml)  { ggml_free(ml); ml = nullptr; }
        if (ctx) { gguf_free(ctx); ctx = nullptr; }
    }
};

static bool is_unquantized_float(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

static ggml_type parse_type(const std::string & s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && strcasecmp(name, s.c_str()) == 0) {
            return (ggml_type) t;
        }
    }
    fprintf(stderr, "Unknown ggml_type: %s\n", s.c_str());
    exit(1);
}

static size_t align_up(size_t off, size_t align) {
    return (off + align - 1) / align * align;
}

static std::string canonical_or_raw(const std::string & p) {
#ifndef _WIN32
    char buf[PATH_MAX];
    if (realpath(p.c_str(), buf)) return std::string(buf);
#endif
    return p;
}

static bool load_imatrix_gguf(const std::string & path,
                              std::unordered_map<std::string, std::vector<float>> & out) {
    ggml_context * ml = nullptr;
    gguf_init_params params = { /*.no_alloc =*/ false, /*.ctx =*/ &ml };
    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx || !ml) {
        fprintf(stderr, "ERROR: Failed to open imatrix GGUF: %s\n", path.c_str());
        return false;
    }

    struct pair_t { ggml_tensor * sum2 = nullptr; ggml_tensor * counts = nullptr; };
    std::unordered_map<std::string, pair_t> map;
    const std::string s_sum2 = ".in_sum2";
    const std::string s_cnt  = ".counts";

    const int64_t nt = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < nt; ++i) {
        std::string name = gguf_get_tensor_name(ctx, i);
        ggml_tensor * t = ggml_get_tensor(ml, name.c_str());
        if (!t || t->type != GGML_TYPE_F32) continue;
        if (name.size() > s_sum2.size() && name.compare(name.size() - s_sum2.size(), s_sum2.size(), s_sum2) == 0) {
            map[name.substr(0, name.size() - s_sum2.size())].sum2 = t;
        } else if (name.size() > s_cnt.size() && name.compare(name.size() - s_cnt.size(), s_cnt.size(), s_cnt) == 0) {
            map[name.substr(0, name.size() - s_cnt.size())].counts = t;
        }
    }

    for (const auto & kv : map) {
        if (!kv.second.sum2 || !kv.second.counts) continue;
        const int64_t nval = ggml_nelements(kv.second.sum2);
        const int64_t ncnt = ggml_nelements(kv.second.counts);
        if (nval <= 0 || ncnt <= 0) continue;
        const float * sum2 = (const float *)kv.second.sum2->data;
        const float * cnts = (const float *)kv.second.counts->data;
        std::vector<float> im(nval);
        const int64_t stride = nval / ncnt;
        for (int64_t j = 0; j < nval; ++j) {
            float c = cnts[std::min<int64_t>(ncnt - 1, j / std::max<int64_t>(1, stride))];
            im[j] = (c > 0.0f) ? (sum2[j] / c) : 0.0f;
        }
        out[kv.first] = std::move(im);
    }

    ggml_free(ml);
    gguf_free(ctx);
    printf("Loaded imatrix (%zu tensor entries) from %s\n", out.size(), path.c_str());
    return true;
}

static std::string hash_file_slice(FILE * fp, size_t abs_off, size_t nbytes, std::vector<uint8_t> & buf) {
    if (fseeko(fp, (off_t)abs_off, SEEK_SET) != 0) {
        fprintf(stderr, "ERROR: fseeko failed at offset %zu\n", abs_off);
        exit(1);
    }
    Sha256 sha;
    size_t rem = nbytes;
    while (rem > 0) {
        size_t chunk = std::min(rem, buf.size());
        if (fread(buf.data(), 1, chunk, fp) != chunk) {
            fprintf(stderr, "ERROR: fread failed while hashing at offset %zu\n", abs_off);
            exit(1);
        }
        sha.update(buf.data(), chunk);
        rem -= chunk;
    }
    return sha.hex_digest();
}

static int run_verify_mode(const std::string & base_path,
                           const std::string & out_path,
                           const std::string & donor_path,
                           const std::vector<std::regex> & transplant_res) {
    donor_file_t f_base, f_out, f_donor;
    if (!f_base.open(base_path)) return 1;
    if (!f_out.open(out_path))   { f_base.close(); return 1; }
    bool has_donor = !donor_path.empty();
    if (has_donor && !f_donor.open(donor_path)) { f_base.close(); f_out.close(); return 1; }

    int64_t n_base = gguf_get_n_tensors(f_base.ctx);
    int64_t n_out  = gguf_get_n_tensors(f_out.ctx);
    if (n_base != n_out) {
        fprintf(stderr, "FAIL: Tensor count mismatch base=%lld out=%lld\n", (long long)n_base, (long long)n_out);
        return 1;
    }

    std::vector<uint8_t> buf(16 * 1024 * 1024);
    int untouched_ok = 0, untouched_fail = 0;
    int transplanted_diff = 0, transplanted_same = 0, transplanted_donor_ok = 0, transplanted_donor_fail = 0;

    for (int64_t i = 0; i < n_base; ++i) {
        std::string name = gguf_get_tensor_name(f_base.ctx, i);
        if (!f_out.has_tensor(name)) {
            fprintf(stderr, "FAIL: Missing tensor in output: %s\n", name.c_str());
            untouched_fail++;
            continue;
        }
        ggml_tensor * tb = f_base.get_tensor(name);
        ggml_tensor * to = f_out.get_tensor(name);
        if (ggml_n_dims(tb) != ggml_n_dims(to) ||
            tb->ne[0] != to->ne[0] || tb->ne[1] != to->ne[1] ||
            tb->ne[2] != to->ne[2] || tb->ne[3] != to->ne[3]) {
            fprintf(stderr, "FAIL: Dimension mismatch on %s\n", name.c_str());
            untouched_fail++;
            continue;
        }

        bool is_tx = false;
        for (const auto & re : transplant_res) {
            if (std::regex_search(name, re)) { is_tx = true; break; }
        }

        std::string hb = hash_file_slice(f_base.fp, f_base.get_abs_offset(name), ggml_nbytes(tb), buf);
        std::string ho = hash_file_slice(f_out.fp,  f_out.get_abs_offset(name),  ggml_nbytes(to), buf);

        if (!is_tx) {
            if (tb->type == to->type && hb == ho) {
                untouched_ok++;
            } else {
                fprintf(stderr, "FAIL [UNTOUCHED MISMATCH]: %s (base=%s %s, out=%s %s)\n",
                        name.c_str(), ggml_type_name(tb->type), hb.c_str(),
                        ggml_type_name(to->type), ho.c_str());
                untouched_fail++;
            }
        } else {
            if (hb != ho || tb->type != to->type) {
                transplanted_diff++;
            } else {
                fprintf(stderr, "WARN [TRANSPLANT IDENTICAL TO BASE]: %s\n", name.c_str());
                transplanted_same++;
            }
            if (has_donor && f_donor.has_tensor(name)) {
                ggml_tensor * td = f_donor.get_tensor(name);
                if (td->type == to->type) {
                    std::string hd = hash_file_slice(f_donor.fp, f_donor.get_abs_offset(name), ggml_nbytes(td), buf);
                    if (hd == ho) transplanted_donor_ok++;
                    else {
                        fprintf(stderr, "FAIL [DONOR MISMATCH]: %s (donor=%s, out=%s)\n",
                                name.c_str(), hd.c_str(), ho.c_str());
                        transplanted_donor_fail++;
                    }
                }
            }
        }
    }

    printf("\n=== VERIFICATION SUMMARY ===\n");
    printf("  Total tensors checked      : %lld\n", (long long)n_base);
    printf("  Untouched BIT-EXACT PASS   : %d\n", untouched_ok);
    printf("  Untouched MISMATCH FAIL    : %d\n", untouched_fail);
    printf("  Transplanted CHANGED       : %d (identical-to-base warns: %d)\n", transplanted_diff, transplanted_same);
    if (has_donor) {
        printf("  Transplanted DONOR EXACT   : %d (mismatches: %d)\n", transplanted_donor_ok, transplanted_donor_fail);
    }

    f_base.close();
    f_out.close();
    if (has_donor) f_donor.close();
    return (untouched_fail == 0 && transplanted_donor_fail == 0) ? 0 : 1;
}

static void print_usage(const char * prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s <base.gguf> <out.gguf> [options]\n"
        "  %s --verify <base.gguf> <out.gguf> [--transplant <regex>]... [--donor <donor.gguf>]\n"
        "\nOptions:\n"
        "  --rule <regex>=<type>         Requantize matching base tensors to <type> (legacy mode)\n"
        "  --donor <donor.gguf>          Primary donor GGUF (preferred for direct byte-for-byte transplant)\n"
        "  --donor-bf16 <bf16.gguf>      High-precision BF16/F16/F32 donor GGUF for single-step quant fallback\n"
        "  --transplant <regex>          Regex selecting tensors to transplant from donor(s) (repeatable)\n"
        "  --policy <mode>               Transplant policy:\n"
        "                                  direct      - copy donor bytes verbatim (adopts donor type; zero requant)\n"
        "                                  match-base  - direct copy if donor type == base type, else quantize\n"
        "                                                from unquantized donor / --donor-bf16 into base type\n"
        "  --allow-double-quant          Allow dequantizing a quantized donor tensor (NOT recommended)\n"
        "  --imatrix <imatrix.gguf>      Optional llama.cpp GGUF importance matrix for BF16 quantization\n"
        "  --set-kv <key>=<value>        Set/override string GGUF KV metadata (e.g. general.name=...)\n"
        "  --manifest <path.tsv>         Write per-tensor SHA-256 manifest during streaming output\n"
        "  --dry-run                     Compute full plan, exact file size & deltas without writing output\n",
        prog, prog);
}

enum class Policy {
    DIRECT,
    MATCH_BASE,
};

enum class Action {
    BASE_COPY,
    BASE_REQUANT,
    DONOR_DIRECT,
    DONOR_QUANT,
    DONOR_BF16_QUANT,
};

static const char * action_name(Action a) {
    switch (a) {
        case Action::BASE_COPY:        return "BASE_COPY";
        case Action::BASE_REQUANT:     return "BASE_REQUANT";
        case Action::DONOR_DIRECT:     return "DONOR_DIRECT";
        case Action::DONOR_QUANT:      return "DONOR_QUANT";
        case Action::DONOR_BF16_QUANT: return "DONOR_BF16_QUANT";
    }
    return "UNKNOWN";
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    bool verify_mode = false;
    bool dry_run = false;
    bool allow_double_quant = false;
    bool policy_explicit = false;
    Policy policy = Policy::DIRECT;

    std::string base_path, out_path, donor_path, donor_bf16_path, imatrix_path, manifest_path;
    std::vector<rule_t> rules;
    std::vector<std::regex> transplant_res;
    std::vector<std::pair<std::string, std::string>> kv_overrides;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--verify") {
            verify_mode = true;
        } else if (arg == "--dry-run") {
            dry_run = true;
        } else if (arg == "--allow-double-quant") {
            allow_double_quant = true;
        } else if (arg == "--rule" && i + 1 < argc) {
            std::string a = argv[++i];
            auto pos = a.rfind('=');
            if (pos == std::string::npos) {
                fprintf(stderr, "Invalid --rule: %s\n", a.c_str());
                return 1;
            }
            rules.push_back({ std::regex(a.substr(0, pos)), parse_type(a.substr(pos + 1)), a.substr(0, pos) });
        } else if (arg == "--donor" && i + 1 < argc) {
            donor_path = argv[++i];
        } else if (arg == "--donor-bf16" && i + 1 < argc) {
            donor_bf16_path = argv[++i];
        } else if (arg == "--transplant" && i + 1 < argc) {
            transplant_res.emplace_back(argv[++i]);
        } else if (arg == "--policy" && i + 1 < argc) {
            std::string m = argv[++i];
            policy_explicit = true;
            if (m == "direct") policy = Policy::DIRECT;
            else if (m == "match-base") policy = Policy::MATCH_BASE;
            else {
                fprintf(stderr, "Unknown --policy: %s (expected direct or match-base)\n", m.c_str());
                return 1;
            }
        } else if (arg == "--imatrix" && i + 1 < argc) {
            imatrix_path = argv[++i];
        } else if (arg == "--manifest" && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if (arg == "--set-kv" && i + 1 < argc) {
            std::string a = argv[++i];
            auto pos = a.find('=');
            if (pos == std::string::npos) {
                fprintf(stderr, "Invalid --set-kv: %s\n", a.c_str());
                return 1;
            }
            kv_overrides.emplace_back(a.substr(0, pos), a.substr(pos + 1));
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (!arg.empty() && arg[0] == '-') {
            fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        } else {
            positional.push_back(arg);
        }
    }

    if (positional.size() < 2) {
        print_usage(argv[0]);
        return 1;
    }
    base_path = positional[0];
    out_path  = positional[1];

    if (verify_mode) {
        return run_verify_mode(base_path, out_path, donor_path, transplant_res);
    }

    if (!dry_run) {
        std::string cb = canonical_or_raw(base_path);
        std::string co = canonical_or_raw(out_path);
        if (cb == co) {
            fprintf(stderr, "SAFETY ABORT: Output path equals base path (%s). Refusing to overwrite base model!\n", out_path.c_str());
            return 1;
        }
        if (!donor_path.empty() && canonical_or_raw(donor_path) == co) {
            fprintf(stderr, "SAFETY ABORT: Output path equals donor path (%s).\n", out_path.c_str());
            return 1;
        }
        if (!donor_bf16_path.empty() && canonical_or_raw(donor_bf16_path) == co) {
            fprintf(stderr, "SAFETY ABORT: Output path equals donor-bf16 path (%s).\n", out_path.c_str());
            return 1;
        }
    }

    if (!policy_explicit && !donor_bf16_path.empty()) {
        policy = Policy::MATCH_BASE;
    }

    donor_file_t f_base, f_donor, f_bf16;
    if (!f_base.open(base_path)) return 1;
    bool has_donor = !donor_path.empty();
    bool has_bf16  = !donor_bf16_path.empty();
    if (has_donor && !f_donor.open(donor_path)) { f_base.close(); return 1; }
    if (has_bf16  && !f_bf16.open(donor_bf16_path)) { f_base.close(); if (has_donor) f_donor.close(); return 1; }

    std::unordered_map<std::string, std::vector<float>> imatrix_map;
    if (!imatrix_path.empty()) {
        if (!load_imatrix_gguf(imatrix_path, imatrix_map)) return 1;
    }

    const int64_t n_tensors = gguf_get_n_tensors(f_base.ctx);
    const size_t  alignment = gguf_get_alignment(f_base.ctx);

    gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, f_base.ctx);
    for (const auto & kv : kv_overrides) {
        gguf_set_val_str(ctx_out, kv.first.c_str(), kv.second.c_str());
    }

    ggml_init_params ip = { /*.mem_size =*/ (size_t)n_tensors * ggml_tensor_overhead() + 2 * 1024 * 1024,
                            /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ml_out = ggml_init(ip);

    struct plan_t {
        std::string name;
        Action action;
        ggml_type base_type;
        ggml_type src_type;
        ggml_type dst_type;
        int64_t ne[GGML_MAX_DIMS];
        int n_dims;
        FILE * src_fp;
        size_t src_off;
        size_t base_bytes;
        size_t src_bytes;
        size_t dst_bytes;
    };

    std::vector<plan_t> plans;
    plans.reserve((size_t)n_tensors);

    size_t total_base_bytes = 0, total_out_bytes = 0;
    int cnt_base_copy = 0, cnt_base_req = 0, cnt_donor_direct = 0, cnt_donor_quant = 0, cnt_bf16_quant = 0;
    std::unordered_set<int> init_quant_types;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(f_base.ctx, i);
        std::string name(cname);
        ggml_tensor * t_base = f_base.get_tensor(name);
        int n_dims = ggml_n_dims(t_base);

        bool do_transplant = false;
        if (has_donor || has_bf16) {
            for (const auto & re : transplant_res) {
                if (std::regex_search(name, re)) { do_transplant = true; break; }
            }
        }

        plan_t pl{};
        pl.name = name;
        pl.base_type = t_base->type;
        pl.n_dims = n_dims;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) pl.ne[d] = t_base->ne[d];
        pl.base_bytes = ggml_nbytes(t_base);

        if (do_transplant) {
            auto check_dims = [&](ggml_tensor * td, const char * tag) {
                if (ggml_n_dims(td) != n_dims ||
                    td->ne[0] != t_base->ne[0] || td->ne[1] != t_base->ne[1] ||
                    td->ne[2] != t_base->ne[2] || td->ne[3] != t_base->ne[3]) {
                    fprintf(stderr, "ERROR: Dimension mismatch on %s between base and %s!\n", name.c_str(), tag);
                    exit(1);
                }
            };

            ggml_tensor * td = (has_donor && f_donor.has_tensor(name)) ? f_donor.get_tensor(name) : nullptr;
            ggml_tensor * tb = (has_bf16  && f_bf16.has_tensor(name))  ? f_bf16.get_tensor(name)  : nullptr;

            if (!td && !tb) {
                fprintf(stderr, "ERROR: Transplant tensor %s not found in any donor GGUF!\n", name.c_str());
                return 1;
            }
            if (td) check_dims(td, "donor");
            if (tb) check_dims(tb, "donor-bf16");

            if (policy == Policy::DIRECT && td != nullptr) {
                pl.action    = Action::DONOR_DIRECT;
                pl.src_fp    = f_donor.fp;
                pl.src_off   = f_donor.get_abs_offset(name);
                pl.src_type  = td->type;
                pl.dst_type  = td->type;
                pl.src_bytes = ggml_nbytes(td);
                cnt_donor_direct++;
            } else {
                // Policy::MATCH_BASE (or no primary donor, only donor-bf16)
                ggml_type target_type = t_base->type;
                for (const auto & r : rules) {
                    if (std::regex_search(name, r.re) && t_base->ne[0] % ggml_blck_size(r.dst_type) == 0) {
                        target_type = r.dst_type;
                        break;
                    }
                }

                if (td && td->type == target_type) {
                    pl.action    = Action::DONOR_DIRECT;
                    pl.src_fp    = f_donor.fp;
                    pl.src_off   = f_donor.get_abs_offset(name);
                    pl.src_type  = td->type;
                    pl.dst_type  = target_type;
                    pl.src_bytes = ggml_nbytes(td);
                    cnt_donor_direct++;
                } else if (td && is_unquantized_float(td->type)) {
                    pl.action    = Action::DONOR_QUANT;
                    pl.src_fp    = f_donor.fp;
                    pl.src_off   = f_donor.get_abs_offset(name);
                    pl.src_type  = td->type;
                    pl.dst_type  = target_type;
                    pl.src_bytes = ggml_nbytes(td);
                    cnt_donor_quant++;
                    init_quant_types.insert((int)pl.dst_type);
                } else if (tb && is_unquantized_float(tb->type)) {
                    pl.action    = Action::DONOR_BF16_QUANT;
                    pl.src_fp    = f_bf16.fp;
                    pl.src_off   = f_bf16.get_abs_offset(name);
                    pl.src_type  = tb->type;
                    pl.dst_type  = target_type;
                    pl.src_bytes = ggml_nbytes(tb);
                    cnt_bf16_quant++;
                    init_quant_types.insert((int)pl.dst_type);
                } else if (td && allow_double_quant) {
                    fprintf(stderr, "WARN: Double-quantizing %s (%s -> %s) because --allow-double-quant is set!\n",
                            name.c_str(), ggml_type_name(td->type), ggml_type_name(target_type));
                    pl.action    = Action::DONOR_QUANT;
                    pl.src_fp    = f_donor.fp;
                    pl.src_off   = f_donor.get_abs_offset(name);
                    pl.src_type  = td->type;
                    pl.dst_type  = target_type;
                    pl.src_bytes = ggml_nbytes(td);
                    cnt_donor_quant++;
                    init_quant_types.insert((int)pl.dst_type);
                } else {
                    fprintf(stderr,
                            "ERROR: Refusing double quantization on %s (donor=%s, target=%s). "
                            "Provide --donor-bf16 <swift-bf16.gguf> or use --policy direct!\n",
                            name.c_str(),
                            td ? ggml_type_name(td->type) : "<none>",
                            ggml_type_name(target_type));
                    return 1;
                }
            }
        } else {
            ggml_type dst_type = t_base->type;
            for (const auto & r : rules) {
                if (std::regex_search(name, r.re)) {
                    if (t_base->ne[0] % ggml_blck_size(r.dst_type) == 0) {
                        dst_type = r.dst_type;
                    } else {
                        fprintf(stderr, "WARN: skipping %s (ne0=%lld not divisible by blck_size %lld)\n",
                                name.c_str(), (long long)t_base->ne[0], (long long)ggml_blck_size(r.dst_type));
                    }
                    break;
                }
            }
            pl.src_fp    = f_base.fp;
            pl.src_off   = f_base.get_abs_offset(name);
            pl.src_type  = t_base->type;
            pl.dst_type  = dst_type;
            pl.src_bytes = pl.base_bytes;
            if (pl.src_type == pl.dst_type) {
                pl.action = Action::BASE_COPY;
                cnt_base_copy++;
            } else {
                pl.action = Action::BASE_REQUANT;
                cnt_base_req++;
                init_quant_types.insert((int)pl.dst_type);
            }
        }

        if (pl.ne[0] % ggml_blck_size(pl.dst_type) != 0) {
            fprintf(stderr, "ERROR: Tensor %s ne0=%lld not divisible by blck_size %lld for %s\n",
                    name.c_str(), (long long)pl.ne[0], (long long)ggml_blck_size(pl.dst_type),
                    ggml_type_name(pl.dst_type));
            return 1;
        }

        ggml_tensor * t_out = ggml_new_tensor(ml_out, pl.dst_type, n_dims, pl.ne);
        ggml_set_name(t_out, name.c_str());
        gguf_add_tensor(ctx_out, t_out);
        pl.dst_bytes = ggml_nbytes(t_out);

        total_base_bytes += pl.base_bytes;
        total_out_bytes  += pl.dst_bytes;
        plans.push_back(pl);

        if (pl.action != Action::BASE_COPY) {
            double delta_mb = ((double)pl.dst_bytes - (double)pl.base_bytes) / 1048576.0;
            printf("  [%-16s] %-36s base=%-7s src=%-7s -> out=%-7s  (%+7.2f MiB)\n",
                   action_name(pl.action), name.c_str(),
                   ggml_type_name(pl.base_type), ggml_type_name(pl.src_type), ggml_type_name(pl.dst_type),
                   delta_mb);
        }
    }

    const size_t meta_size = gguf_get_meta_size(ctx_out);
    const size_t data_off_out = align_up(meta_size, alignment);
    size_t exact_file_bytes = data_off_out;
    for (int64_t i = 0; i < n_tensors; ++i) {
        size_t end_i = data_off_out + gguf_get_tensor_offset(ctx_out, i) + plans[(size_t)i].dst_bytes;
        if (end_i > exact_file_bytes) exact_file_bytes = end_i;
    }

    printf("\n=== SURGICAL PLAN SUMMARY ===\n");
    printf("  Total tensors         : %lld\n", (long long)n_tensors);
    printf("  BASE_COPY (untouched) : %d\n", cnt_base_copy);
    printf("  BASE_REQUANT          : %d\n", cnt_base_req);
    printf("  DONOR_DIRECT (exact)  : %d\n", cnt_donor_direct);
    printf("  DONOR_QUANT (float)   : %d\n", cnt_donor_quant);
    printf("  DONOR_BF16_QUANT      : %d\n", cnt_bf16_quant);
    printf("  Tensor payload        : %.4f GB -> %.4f GB (%+.2f MiB)\n",
           total_base_bytes / 1e9, total_out_bytes / 1e9,
           ((double)total_out_bytes - (double)total_base_bytes) / 1048576.0);
    printf("  Exact output GGUF     : %zu bytes (%.4f GB / %.4f GiB)\n",
           exact_file_bytes, exact_file_bytes / 1e9, exact_file_bytes / 1073741824.0);
    fflush(stdout);

    if (dry_run) {
        printf("DRY-RUN complete. No files written.\n");
        ggml_free(ml_out);
        gguf_free(ctx_out);
        f_base.close();
        if (has_donor) f_donor.close();
        if (has_bf16)  f_bf16.close();
        return 0;
    }

    for (int t : init_quant_types) {
        ggml_quantize_init((ggml_type)t);
    }

    FILE * fout = fopen(out_path.c_str(), "wb");
    if (!fout) {
        fprintf(stderr, "ERROR: Failed to open output file for writing: %s\n", out_path.c_str());
        return 1;
    }

    FILE * fman = nullptr;
    if (!manifest_path.empty()) {
        fman = fopen(manifest_path.c_str(), "w");
        if (!fman) {
            fprintf(stderr, "ERROR: Failed to open manifest file: %s\n", manifest_path.c_str());
            fclose(fout);
            return 1;
        }
        fprintf(fman, "index\tname\taction\tbase_type\tsrc_type\tdst_type\tnbytes\toffset\tsha256\n");
    }

    std::vector<uint8_t> meta_buf(meta_size);
    gguf_get_meta_data(ctx_out, meta_buf.data());
    if (fwrite(meta_buf.data(), 1, meta_size, fout) != meta_size) {
        fprintf(stderr, "ERROR: Failed writing GGUF header\n");
        return 1;
    }
    size_t cur_pos = meta_size;
    size_t pad0 = data_off_out - cur_pos;
    if (pad0 > 0) {
        std::vector<uint8_t> z(pad0, 0);
        if (fwrite(z.data(), 1, pad0, fout) != pad0) {
            fprintf(stderr, "ERROR: Failed writing header padding\n");
            return 1;
        }
        cur_pos += pad0;
    }

    std::vector<uint8_t> copy_buf(16 * 1024 * 1024);

    for (int64_t i = 0; i < n_tensors; ++i) {
        const auto & pl = plans[(size_t)i];
        const size_t rel_off = gguf_get_tensor_offset(ctx_out, i);
        const size_t expected_off = data_off_out + rel_off;
        if (cur_pos < expected_off) {
            size_t pad = expected_off - cur_pos;
            std::vector<uint8_t> z(pad, 0);
            if (fwrite(z.data(), 1, pad, fout) != pad) {
                fprintf(stderr, "ERROR: Write error padding before %s\n", pl.name.c_str());
                return 1;
            }
            cur_pos += pad;
        }
        if (cur_pos != expected_off) {
            fprintf(stderr, "ERROR: Offset mismatch at %s: cur=%zu expected=%zu\n",
                    pl.name.c_str(), cur_pos, expected_off);
            return 1;
        }

        if (fseeko(pl.src_fp, (off_t)pl.src_off, SEEK_SET) != 0) {
            fprintf(stderr, "ERROR: fseeko failed for %s\n", pl.name.c_str());
            return 1;
        }

        Sha256 sha;
        if (pl.src_type == pl.dst_type) {
            size_t rem = pl.src_bytes;
            while (rem > 0) {
                size_t chunk = std::min(rem, copy_buf.size());
                if (fread(copy_buf.data(), 1, chunk, pl.src_fp) != chunk) {
                    fprintf(stderr, "ERROR: Read error on %s\n", pl.name.c_str());
                    return 1;
                }
                if (fman) sha.update(copy_buf.data(), chunk);
                if (fwrite(copy_buf.data(), 1, chunk, fout) != chunk) {
                    fprintf(stderr, "ERROR: Write error on %s\n", pl.name.c_str());
                    return 1;
                }
                rem -= chunk;
            }
            cur_pos += pl.dst_bytes;
        } else {
            const int64_t ne0 = pl.ne[0];
            const int64_t n_rows = pl.ne[1] * pl.ne[2] * pl.ne[3];
            const size_t src_row_bytes = ggml_row_size(pl.src_type, ne0);
            const size_t dst_row_bytes = ggml_row_size(pl.dst_type, ne0);
            const auto * traits_src = ggml_get_type_traits(pl.src_type);
            if (pl.src_type != GGML_TYPE_F32 && (!traits_src || !traits_src->to_float)) {
                fprintf(stderr, "ERROR: No to_float for %s\n", ggml_type_name(pl.src_type));
                return 1;
            }

            const float * im_ptr = nullptr;
            auto it_im = imatrix_map.find(pl.name);
            if (it_im != imatrix_map.end() && (int64_t)it_im->second.size() >= ne0) {
                im_ptr = it_im->second.data();
            }

            const int64_t target_floats = 16 * 1024 * 1024; // 64 MiB F32 working set
            const int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(n_rows, target_floats / ne0));
            std::vector<uint8_t> src_chunk((size_t)chunk_rows * src_row_bytes);
            std::vector<uint8_t> dst_chunk((size_t)chunk_rows * dst_row_bytes);
            std::vector<float>   f32_chunk((pl.src_type == GGML_TYPE_F32) ? 1 : ((size_t)chunk_rows * (size_t)ne0));

            int64_t done_rows = 0;
            while (done_rows < n_rows) {
                int64_t rows = std::min<int64_t>(chunk_rows, n_rows - done_rows);
                size_t rbytes = (size_t)rows * src_row_bytes;
                size_t wbytes = (size_t)rows * dst_row_bytes;
                if (fread(src_chunk.data(), 1, rbytes, pl.src_fp) != rbytes) {
                    fprintf(stderr, "ERROR: Read error quantizing %s\n", pl.name.c_str());
                    return 1;
                }

                #pragma omp parallel for schedule(static)
                for (int64_t r = 0; r < rows; ++r) {
                    const float * row_f32 = nullptr;
                    if (pl.src_type == GGML_TYPE_F32) {
                        row_f32 = (const float *)(src_chunk.data() + (size_t)r * src_row_bytes);
                    } else {
                        traits_src->to_float(src_chunk.data() + (size_t)r * src_row_bytes,
                                             f32_chunk.data() + (size_t)r * (size_t)ne0,
                                             ne0);
                        row_f32 = f32_chunk.data() + (size_t)r * (size_t)ne0;
                    }
                    ggml_quantize_chunk(pl.dst_type,
                                        row_f32,
                                        dst_chunk.data() + (size_t)r * dst_row_bytes,
                                        0, 1, ne0, im_ptr);
                }

                if (fman) sha.update(dst_chunk.data(), wbytes);
                if (fwrite(dst_chunk.data(), 1, wbytes, fout) != wbytes) {
                    fprintf(stderr, "ERROR: Write error quantizing %s\n", pl.name.c_str());
                    return 1;
                }
                done_rows += rows;
            }
            cur_pos += pl.dst_bytes;
        }

        if (fman) {
            fprintf(fman, "%lld\t%s\t%s\t%s\t%s\t%s\t%zu\t%zu\t%s\n",
                    (long long)i, pl.name.c_str(), action_name(pl.action),
                    ggml_type_name(pl.base_type), ggml_type_name(pl.src_type), ggml_type_name(pl.dst_type),
                    pl.dst_bytes, rel_off, sha.hex_digest().c_str());
        }
    }

    if (fman) fclose(fman);
    fclose(fout);
    ggml_quantize_free();
    ggml_free(ml_out);
    gguf_free(ctx_out);
    f_base.close();
    if (has_donor) f_donor.close();
    if (has_bf16)  f_bf16.close();

    printf("DONE -> %s (%zu bytes, %.4f GB / %.4f GiB)\n",
           out_path.c_str(), cur_pos, cur_pos / 1e9, cur_pos / 1073741824.0);
    return 0;
}

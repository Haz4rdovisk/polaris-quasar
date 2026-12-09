#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <regex>
#include <fstream>
#include <iostream>
#include <omp.h>

struct rule_t {
    std::regex re;
    ggml_type dst_type;
    std::string pattern;
};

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

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in.gguf> <out.gguf> [--rule <regex>=<type>]...\n", argv[0]);
        return 1;
    }
    const char * in_path  = argv[1];
    const char * out_path = argv[2];

    std::vector<rule_t> rules;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--rule") == 0 && i + 1 < argc) {
            std::string arg = argv[++i];
            auto pos = arg.rfind('=');
            if (pos == std::string::npos) {
                fprintf(stderr, "Invalid rule: %s\n", arg.c_str());
                return 1;
            }
            std::string pat = arg.substr(0, pos);
            std::string tname = arg.substr(pos + 1);
            rules.push_back({ std::regex(pat), parse_type(tname), pat });
        }
    }

    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * ctx_in = gguf_init_from_file(in_path, params);
    if (!ctx_in) {
        fprintf(stderr, "Failed to open input GGUF: %s\n", in_path);
        return 1;
    }

    // Also load ggml_context metadata for tensor dims
    ggml_context * ml_in = nullptr;
    gguf_init_params params_ml = { /*.no_alloc =*/ true, /*.ctx =*/ &ml_in };
    gguf_context * ctx_meta = gguf_init_from_file(in_path, params_ml);
    if (!ctx_meta || !ml_in) {
        fprintf(stderr, "Failed to load tensor metadata: %s\n", in_path);
        return 1;
    }

    const int64_t n_tensors = gguf_get_n_tensors(ctx_meta);
    const size_t data_off_in = gguf_get_data_offset(ctx_meta);
    const size_t alignment   = gguf_get_alignment(ctx_meta);

    gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, ctx_meta);

    ggml_init_params ip = { /*.mem_size =*/ (size_t)n_tensors * ggml_tensor_overhead() + 1024 * 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ml_out = ggml_init(ip);

    struct plan_t {
        std::string name;
        ggml_type src_type;
        ggml_type dst_type;
        int64_t ne[GGML_MAX_DIMS];
        int n_dims;
        size_t src_off;
        size_t src_bytes;
        size_t dst_bytes;
    };
    std::vector<plan_t> plans;
    plans.reserve(n_tensors);

    size_t total_in_bytes = 0, total_out_bytes = 0;
    int converted = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_meta, i);
        ggml_tensor * t_in = ggml_get_tensor(ml_in, name);
        ggml_type src_type = t_in->type;
        ggml_type dst_type = src_type;

        for (const auto & r : rules) {
            if (std::regex_search(name, r.re)) {
                if (t_in->ne[0] % ggml_blck_size(r.dst_type) == 0) {
                    dst_type = r.dst_type;
                } else {
                    fprintf(stderr, "WARN: skipping %s (ne0=%lld not divisible by blck_size %lld)\n",
                            name, (long long)t_in->ne[0], (long long)ggml_blck_size(r.dst_type));
                }
                break;
            }
        }

        int n_dims = ggml_n_dims(t_in);
        ggml_tensor * t_out = ggml_new_tensor(ml_out, dst_type, n_dims, t_in->ne);
        ggml_set_name(t_out, name);
        gguf_add_tensor(ctx_out, t_out);

        plan_t pl;
        pl.name = name;
        pl.src_type = src_type;
        pl.dst_type = dst_type;
        pl.n_dims = n_dims;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) pl.ne[d] = t_in->ne[d];
        pl.src_off = data_off_in + gguf_get_tensor_offset(ctx_meta, i);
        pl.src_bytes = ggml_nbytes(t_in);
        pl.dst_bytes = ggml_nbytes(t_out);
        plans.push_back(pl);

        total_in_bytes += pl.src_bytes;
        total_out_bytes += pl.dst_bytes;
        if (src_type != dst_type) {
            converted++;
            if (converted <= 25 || pl.src_bytes > 10*1024*1024) {
                printf("  [PLAN] %-42s %7s -> %-7s  %8.2f MiB -> %8.2f MiB\n",
                       name, ggml_type_name(src_type), ggml_type_name(dst_type),
                       pl.src_bytes/1048576.0, pl.dst_bytes/1048576.0);
            }
        }
    }
    printf("Total tensors: %lld, converting: %d, size: %.2f GiB -> %.2f GiB\n",
           (long long)n_tensors, converted, total_in_bytes/1073741824.0, total_out_bytes/1073741824.0);
    fflush(stdout);

    // Write GGUF header (meta only)
    const size_t meta_size = gguf_get_meta_size(ctx_out);
    std::vector<uint8_t> meta_buf(meta_size);
    gguf_get_meta_data(ctx_out, meta_buf.data());

    FILE * fin = fopen(in_path, "rb");
    FILE * fout = fopen(out_path, "wb");
    if (!fin || !fout) {
        fprintf(stderr, "Failed to open input/output file handles\n");
        return 1;
    }

    fwrite(meta_buf.data(), 1, meta_size, fout);
    size_t cur_pos = meta_size;
    size_t pad0 = align_up(cur_pos, alignment) - cur_pos;
    if (pad0 > 0) {
        std::vector<uint8_t> z(pad0, 0);
        fwrite(z.data(), 1, pad0, fout);
        cur_pos += pad0;
    }

    const size_t data_off_out = cur_pos;
    std::vector<uint8_t> copy_buf(16 * 1024 * 1024);

    for (int64_t i = 0; i < n_tensors; ++i) {
        const auto & pl = plans[i];
        const size_t expected_off = data_off_out + gguf_get_tensor_offset(ctx_out, i);
        if (cur_pos < expected_off) {
            size_t pad = expected_off - cur_pos;
            std::vector<uint8_t> z(pad, 0);
            fwrite(z.data(), 1, pad, fout);
            cur_pos += pad;
        }
        if (cur_pos != expected_off) {
            fprintf(stderr, "Offset mismatch at %s: cur=%zu expected=%zu\n", pl.name.c_str(), cur_pos, expected_off);
            return 1;
        }

        fseeko(fin, (off_t)pl.src_off, SEEK_SET);

        if (pl.src_type == pl.dst_type) {
            size_t rem = pl.src_bytes;
            while (rem > 0) {
                size_t chunk = std::min(rem, copy_buf.size());
                if (fread(copy_buf.data(), 1, chunk, fin) != chunk) {
                    fprintf(stderr, "Read error on %s\n", pl.name.c_str());
                    return 1;
                }
                if (fwrite(copy_buf.data(), 1, chunk, fout) != chunk) {
                    fprintf(stderr, "Write error on %s\n", pl.name.c_str());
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
            if (!traits_src || !traits_src->to_float) {
                fprintf(stderr, "No to_float for %s\n", ggml_type_name(pl.src_type));
                return 1;
            }

            // Stream in chunks of ~64 MiB of F32 working set
            const int64_t target_floats = 16 * 1024 * 1024; // 64 MiB F32
            const int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(n_rows, target_floats / ne0));
            std::vector<uint8_t> src_chunk(chunk_rows * src_row_bytes);
            std::vector<uint8_t> dst_chunk(chunk_rows * dst_row_bytes);
            std::vector<float>   f32_chunk(chunk_rows * ne0);

            int64_t done_rows = 0;
            while (done_rows < n_rows) {
                int64_t rows = std::min<int64_t>(chunk_rows, n_rows - done_rows);
                size_t rbytes = rows * src_row_bytes;
                size_t wbytes = rows * dst_row_bytes;
                if (fread(src_chunk.data(), 1, rbytes, fin) != rbytes) {
                    fprintf(stderr, "Read error quantizing %s\n", pl.name.c_str());
                    return 1;
                }

                #pragma omp parallel for schedule(static)
                for (int64_t r = 0; r < rows; ++r) {
                    traits_src->to_float(src_chunk.data() + r * src_row_bytes,
                                         f32_chunk.data() + r * ne0,
                                         ne0);
                    ggml_quantize_chunk(pl.dst_type,
                                        f32_chunk.data() + r * ne0,
                                        dst_chunk.data() + r * dst_row_bytes,
                                        0, 1, ne0, nullptr);
                }

                if (fwrite(dst_chunk.data(), 1, wbytes, fout) != wbytes) {
                    fprintf(stderr, "Write error quantizing %s\n", pl.name.c_str());
                    return 1;
                }
                done_rows += rows;
                if (n_rows > 1000000 && (done_rows % (chunk_rows * 20) == 0 || done_rows == n_rows)) {
                    printf("    %s: %lld / %lld rows (%.1f%%)\n", pl.name.c_str(),
                           (long long)done_rows, (long long)n_rows, 100.0 * done_rows / n_rows);
                    fflush(stdout);
                }
            }
            cur_pos += pl.dst_bytes;
        }
    }

    fclose(fin);
    fclose(fout);
    ggml_free(ml_out);
    ggml_free(ml_in);
    gguf_free(ctx_out);
    gguf_free(ctx_meta);
    gguf_free(ctx_in);
    printf("DONE -> %s (%.2f GiB)\n", out_path, cur_pos / 1073741824.0);
    return 0;
}


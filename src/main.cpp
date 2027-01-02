#include <cstdio>
#include "loader.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.bin>\n", argv[0]);
        return 1;
    }

    auto f = pagedlm::map_file(argv[1]);

    if (f.base == nullptr) return 1;

    std::printf("file size: %zu, first 4 bytes as chars: %.4s\n", f.size, (const char*)f.base);

    pagedlm::Header h;
    if (!pagedlm::read_header(f, h)) { pagedlm::unmap_file(f); return 1; }

    std::printf("version %u, arch %u, dtype %u, n_tensors %u, n_layer %u, n_head %u, n_kv_head %u, "
                "d_model %u, d_ff %u, vocab_size %u, max_seq_len %u, tied_embeddings %u, norm_eps %g\n",
                h.version, h.arch, h.dtype, h.n_tensors, h.n_layer, h.n_head, h.n_kv_head,
                h.d_model, h.d_ff, h.vocab_size, h.max_seq_len, h.tied_embeddings, h.norm_eps);

    if (!pagedlm::validate_index(f, h)) { pagedlm::unmap_file(f); return 1; }

    std::printf("index OK: %u tensors, data starts at %llu\n",
                h.n_tensors, (unsigned long long)pagedlm::data_start(h));
    

    if (!pagedlm::check_shapes(f, h)) { pagedlm::unmap_file(f); return 1; }

    std::printf("shapes OK: %u tensors\n", h.n_tensors);

    pagedlm::unmap_file(f);

    return 0;
}

#pragma once

#include <cstddef>
#include <cstdint>

namespace pagedlm {
    
struct MappedFile { 
    const uint8_t* base;
    size_t size;
};

struct Header {
    char magic[4];
    uint32_t version;
    uint32_t arch;
    uint32_t dtype;
    uint32_t n_tensors;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t tied_embeddings;
    float norm_eps;
};

static_assert(sizeof(Header) == 56, "Header must match docs/format.md (56 B)");

MappedFile map_file(const char* path);

void unmap_file(MappedFile& f);

bool read_header(const MappedFile& f, Header& h);

}


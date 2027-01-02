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
static_assert(offsetof(Header, magic) == 0, "Header::magic must be at offset 0 (docs/format.md)");
static_assert(offsetof(Header, version) == 4, "Header::version must be at offset 4 (docs/format.md)");
static_assert(offsetof(Header, arch) == 8, "Header::arch must be at offset 8 (docs/format.md)");
static_assert(offsetof(Header, dtype) == 12, "Header::dtype must be at offset 12 (docs/format.md)");
static_assert(offsetof(Header, n_tensors) == 16, "Header::n_tensors must be at offset 16 (docs/format.md)");
static_assert(offsetof(Header, n_layer) == 20, "Header::n_layer must be at offset 20 (docs/format.md)");
static_assert(offsetof(Header, n_head) == 24, "Header::n_head must be at offset 24 (docs/format.md)");
static_assert(offsetof(Header, n_kv_head) == 28, "Header::n_kv_head must be at offset 28 (docs/format.md)");
static_assert(offsetof(Header, d_model) == 32, "Header::d_model must be at offset 32 (docs/format.md)");
static_assert(offsetof(Header, d_ff) == 36, "Header::d_ff must be at offset 36 (docs/format.md)");
static_assert(offsetof(Header, vocab_size) == 40, "Header::vocab_size must be at offset 40 (docs/format.md)");
static_assert(offsetof(Header, max_seq_len) == 44, "Header::max_seq_len must be at offset 44 (docs/format.md)");
static_assert(offsetof(Header, tied_embeddings) == 48, "Header::tied_embeddings must be at offset 48 (docs/format.md)");
static_assert(offsetof(Header, norm_eps) == 52, "Header::norm_eps must be at offset 52 (docs/format.md)");

struct IndexEntry {
    char name[64];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t byte_offset;
    uint64_t byte_size;
};

static_assert(sizeof(IndexEntry) == 104, "IndexEntry must match docs/format.md (104 B)");
static_assert(offsetof(IndexEntry, name) == 0, "IndexEntry::name must be at offset 0 (docs/format.md)");
static_assert(offsetof(IndexEntry, dtype) == 64, "IndexEntry::dtype must be at offset 64 (docs/format.md)");
static_assert(offsetof(IndexEntry, ndim) == 68, "IndexEntry::ndim must be at offset 68 (docs/format.md)");
static_assert(offsetof(IndexEntry, shape) == 72, "IndexEntry::shape must be at offset 72 (docs/format.md)");
static_assert(offsetof(IndexEntry, byte_offset) == 88, "IndexEntry::byte_offset must be at offset 88 (docs/format.md)");
static_assert(offsetof(IndexEntry, byte_size) == 96, "IndexEntry::byte_size must be at offset 96 (docs/format.md)");


MappedFile map_file(const char* path);

void unmap_file(MappedFile& f);

bool read_header(const MappedFile& f, Header& h);

// Where tensor data begins: end of the index, rounded up to a multiple of 64.
uint64_t data_start(const Header& h);

bool validate_index(const MappedFile& f, const Header& h);

bool check_shapes(const MappedFile& f, const Header& h);

}


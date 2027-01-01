#include "loader.h"
#include <cinttypes>
#include <cstdio>
#include <fcntl.h>
#include <cerrno>
#include <cstring>
#include <cstddef>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

namespace pagedlm {

namespace {

constexpr uint64_t kHeaderSize = 256;  // docs/format.md: header is 256 B, index starts right after
constexpr uint64_t kElemSize = 4;      // read_header only accepts dtype 0 (FP32)

uint64_t round_up_64(uint64_t n) {
    return (n + 63) & ~uint64_t{63};
}

}


MappedFile map_file(const char* path) {
    
    pagedlm::MappedFile file;
    int fd;
    struct stat st;
    size_t size;
    
    file.base = (uint8_t*)nullptr;
    file.size = (size_t)0;

    if ((fd = open(path, O_RDONLY)) == -1) {
        fprintf(stderr, "open %s: %s\n", path, std::strerror(errno));
        return file;
    }

    if (fstat(fd, &st) == -1) {
        fprintf(stderr, "fstat %s: %s\n", path, std::strerror(errno));
        close(fd);
        return file;
    }
    
    size = (size_t)st.st_size;

    if (size < 256) {
        fprintf(stderr, "file size too small (%zu): %s\n", size, path);
        close(fd);
        return file;
    }

    void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);

    if (p == MAP_FAILED) {
        fprintf(stderr, "map failed %s: %s\n", path, std::strerror(errno));
        close(fd);
        return file;
    }

    close(fd);

    file.base = (const uint8_t*)p;
    file.size = size;

    return file;
}

void unmap_file(MappedFile& f) {
    if (f.base != nullptr) {
        munmap((void *)f.base, f.size);
    }

    f.base = nullptr;
    f.size = 0;
}

bool read_header(const MappedFile& f, Header& h) {
    std::memcpy(&h, f.base, sizeof h);

    if (memcmp(h.magic, "PGLM", 4) != 0) {
        fprintf(stderr, "bad magic: expected PGLM, got %.4s\n", h.magic);
        return false;
    } else if (h.version != 1) {
        fprintf(stderr, "unsupported version: expected 1, got %u\n", h.version);
        return false;
    } else if (h.dtype != 0) {
        fprintf(stderr, "unsupported dtype: expected 0 (FP32), got %u\n", h.dtype);
        return false;
    }

    return true;
}

uint64_t data_start(const Header& h) {
    // Widen before multiplying: n_tensors * 104 in uint32_t wraps for a corrupt count.
    return round_up_64(kHeaderSize + (uint64_t)h.n_tensors * sizeof(IndexEntry));
}

bool validate_index(const MappedFile& f, const Header& h) {

    const uint64_t start = data_start(h);

    if (start > f.size) {
        fprintf(stderr, "index does not fit: %u entries put data start at %" PRIu64 ", file size is %zu\n",
                h.n_tensors, start, f.size);
        return false;
    }

    // End of the previous tensor. The first tensor may not begin inside the index.
    uint64_t prev_end = start;
    IndexEntry e;

    for (uint32_t k = 0; k < h.n_tensors; k++) {
        std::memcpy(&e, f.base + kHeaderSize + k * sizeof e, sizeof e);

        // 1. First, so every later message can print the name safely with %s.
        if (std::memchr(e.name, '\0', sizeof e.name) == nullptr) {
            fprintf(stderr, "entry %u: name has no NUL within %zu bytes\n", k, sizeof e.name);
            return false;
        }

        // 2. dtype
        if (e.dtype != h.dtype) {
            fprintf(stderr, "entry %u (%s): dtype %u, header dtype is %u\n", k, e.name, e.dtype, h.dtype);
            return false;
        }

        // 3. ndim and shape: used dims > 0, unused dims == 0
        if (e.ndim < 1 || e.ndim > 2) {
            fprintf(stderr, "entry %u (%s): ndim %u, expected 1 or 2\n", k, e.name, e.ndim);
            return false;
        }

        uint64_t n_elems = 1;
        for (uint32_t d = 0; d < 4; d++) {
            if (d < e.ndim && e.shape[d] == 0) {
                fprintf(stderr, "entry %u (%s): shape[%u] is 0, used dims must be > 0\n", k, e.name, d);
                return false;
            }
            if (d >= e.ndim && e.shape[d] != 0) {
                fprintf(stderr, "entry %u (%s): shape[%u] is %u, unused dims must be 0\n",
                        k, e.name, d, e.shape[d]);
                return false;
            }
            if (d < e.ndim) n_elems *= e.shape[d];
        }

        // 4. byte_size == n_elems * 4, checked by division: n_elems * 4 can wrap in uint64_t
        //    (two u32 dims can reach ~2^64), but byte_size / 4 cannot.
        if (e.byte_size % kElemSize != 0 || e.byte_size / kElemSize != n_elems) {
            fprintf(stderr, "entry %u (%s): byte_size %" PRIu64 ", shape implies %" PRIu64 " elements x %" PRIu64 " B\n",
                    k, e.name, e.byte_size, n_elems, kElemSize);
            return false;
        }

        // 5. alignment
        if (e.byte_offset % 64 != 0) {
            fprintf(stderr, "entry %u (%s): byte_offset %" PRIu64 " is not a multiple of 64 (remainder %" PRIu64 ")\n",
                    k, e.name, e.byte_offset, e.byte_offset % 64);
            return false;
        }

        // 6. order: no overlap with the previous tensor (or, for the first, with the index)
        if (e.byte_offset < prev_end) {
            fprintf(stderr, "entry %u (%s): byte_offset %" PRIu64 " is before the previous end %" PRIu64 "\n",
                    k, e.name, e.byte_offset, prev_end);
            return false;
        }

        // 7. bounds, overflow-safe: the first half stops the subtraction from wrapping
        if (!(e.byte_offset <= f.size && e.byte_size <= f.size - e.byte_offset)) {
            fprintf(stderr, "entry %u (%s): offset %" PRIu64 " + size %" PRIu64 " runs past file size %zu\n",
                    k, e.name, e.byte_offset, e.byte_size, f.size);
            return false;
        }

        // Safe: check 7 guarantees byte_offset + byte_size <= f.size, so this cannot wrap.
        prev_end = e.byte_offset + e.byte_size;
    }

    return true;
}

}

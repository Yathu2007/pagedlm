// Corruption test for the loader.
//
// Maps a real model file copy-on-write (MAP_PRIVATE + PROT_WRITE: writes go to
// private pages and never reach the disk), applies one corruption at a time to
// the header or index, and checks two things:
//   1. the loader rejects it, and
//   2. the *expected* check rejects it (matched on the stderr message),
// so a case can't pass because some unrelated check happened to fire first.
// Before each case the header + index bytes are restored from a pristine copy.
//
// Usage: test_loader <model.bin>. Exits 77 (CTest "skipped") if the file is missing.

#include "loader.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

using pagedlm::Header;
using pagedlm::IndexEntry;
using pagedlm::MappedFile;

namespace {

constexpr uint64_t kHeaderSize = 256;

uint8_t* g_base = nullptr;
size_t g_size = 0;

// Entries go through memcpy, as in the loader: read a copy, change it, write it back.
IndexEntry get_entry(uint32_t k) {
    IndexEntry e;
    std::memcpy(&e, g_base + kHeaderSize + k * sizeof e, sizeof e);
    return e;
}

void put_entry(uint32_t k, const IndexEntry& e) {
    std::memcpy(g_base + kHeaderSize + k * sizeof e, &e, sizeof e);
}

Header get_header() {
    Header h;
    std::memcpy(&h, g_base, sizeof h);
    return h;
}

void put_header(const Header& h) { std::memcpy(g_base, &h, sizeof h); }

// Same sequence as main: header, then the index, then the shapes against the config.
bool run_loader() {
    MappedFile f{g_base, g_size};
    Header h;
    if (!pagedlm::read_header(f, h)) return false;
    return pagedlm::validate_index(f, h) && pagedlm::check_shapes(f, h);
}

// Runs the loader with fd 2 redirected to a temp file and returns what it printed.
std::string capture_stderr(bool& ok) {
    std::fflush(stderr);
    int saved = dup(2);
    FILE* tmp = std::tmpfile();
    dup2(fileno(tmp), 2);

    ok = run_loader();

    std::fflush(stderr);
    dup2(saved, 2);
    close(saved);

    std::string out;
    std::rewind(tmp);
    char buf[512];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, tmp)) > 0) out.append(buf, n);
    std::fclose(tmp);
    return out;
}

struct Case {
    const char* name;
    std::function<void()> corrupt;
    std::vector<const char*> expect;  // every substring must appear in stderr
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.bin>\n", argv[0]);
        return 2;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd == -1) {
        std::printf("SKIP: %s not found (run scripts/export_gpt2.py first)\n", argv[1]);
        return 77;
    }
    struct stat st;
    fstat(fd, &st);
    g_size = (size_t)st.st_size;
    void* p = mmap(nullptr, g_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        std::perror("mmap");
        return 2;
    }
    g_base = (uint8_t*)p;

    // Preconditions: the cases below are written against the GPT-2 export. If the
    // file changes shape, fail here instead of silently testing something else.
    const Header h0 = get_header();
    const uint32_t last = h0.n_tensors - 1;
    if (h0.n_tensors != 148 || std::strcmp(get_entry(5).name, "layers.0.attn.qkv.bias") != 0 ||
        get_entry(5).byte_size != 9216 || get_entry(last).byte_offset + get_entry(last).byte_size != g_size) {
        std::printf("FAIL: %s is not the expected GPT-2 export (148 tensors, entry 5 = qkv.bias, "
                    "last tensor ends at EOF)\n", argv[1]);
        return 1;
    }

    const uint64_t meta_size = pagedlm::data_start(h0);  // header + index + padding
    const std::vector<uint8_t> pristine(g_base, g_base + meta_size);

    const std::vector<Case> cases = {
        // --- header (read_header / start of validate_index) ---
        {"bad magic", [] { g_base[0] = 'X'; }, {"bad magic"}},
        {"version 2", [] { Header h = get_header(); h.version = 2; put_header(h); },
         {"unsupported version"}},
        {"header dtype 1", [] { Header h = get_header(); h.dtype = 1; put_header(h); },
         {"unsupported dtype"}},
        {"n_tensors = 2^32-1: index can't fit",
         [] { Header h = get_header(); h.n_tensors = 0xFFFFFFFFu; put_header(h); },
         {"index does not fit"}},

        // --- check 1: name ---
        {"entry 0 name has no NUL",
         [] { IndexEntry e = get_entry(0); std::memset(e.name, 'A', sizeof e.name); put_entry(0, e); },
         {"entry 0:", "name has no NUL"}},

        // --- check 2: dtype ---
        {"entry 3 dtype != header dtype",
         [] { IndexEntry e = get_entry(3); e.dtype = 1; put_entry(3, e); },
         {"entry 3 (layers.0.ln1.bias)", "dtype 1, header dtype is 0"}},

        // --- check 3: ndim and shape ---
        {"entry 2 ndim 0", [] { IndexEntry e = get_entry(2); e.ndim = 0; put_entry(2, e); },
         {"entry 2 ", "ndim 0, expected 1 or 2"}},
        {"entry 2 ndim 3", [] { IndexEntry e = get_entry(2); e.ndim = 3; put_entry(2, e); },
         {"entry 2 ", "ndim 3, expected 1 or 2"}},
        {"entry 4 used dim is 0", [] { IndexEntry e = get_entry(4); e.shape[1] = 0; put_entry(4, e); },
         {"entry 4 ", "shape[1] is 0"}},
        {"entry 2 unused dim nonzero", [] { IndexEntry e = get_entry(2); e.shape[1] = 5; put_entry(2, e); },
         {"entry 2 ", "shape[1] is 5, unused dims must be 0"}},

        // --- check 4: byte_size vs shape ---
        {"D1c: entry 5 byte_size +64",
         [] { IndexEntry e = get_entry(5); e.byte_size += 64; put_entry(5, e); },
         {"entry 5 (layers.0.attn.qkv.bias)", "byte_size 9280", "2304 elements"}},
        {"entry 5 byte_size -4",
         [] { IndexEntry e = get_entry(5); e.byte_size -= 4; put_entry(5, e); },
         {"entry 5 ", "byte_size 9212"}},
        {"D1d-D: entry 5 byte_size +2 (not a multiple of 4)",
         [] { IndexEntry e = get_entry(5); e.byte_size += 2; put_entry(5, e); },
         {"entry 5 ", "byte_size 9218"}},
        {"D1: shape (2^62+1 elems) fools n_elems*4 == 4",
         [] {
             IndexEntry e = get_entry(5);
             e.ndim = 2; e.shape[0] = 2147549185u; e.shape[1] = 2147418113u; e.byte_size = 4;
             put_entry(5, e);
         },
         {"entry 5 ", "byte_size 4", "4611686018427387905 elements"}},
        {"D1b: [2^31, 2^31] with byte_size 0",
         [] {
             IndexEntry e = get_entry(5);
             e.ndim = 2; e.shape[0] = 1u << 31; e.shape[1] = 1u << 31; e.byte_size = 0;
             put_entry(5, e);
         },
         {"entry 5 ", "byte_size 0", "4611686018427387904 elements"}},

        // --- check 5: alignment ---
        {"entry 7 byte_offset +4",
         [] { IndexEntry e = get_entry(7); e.byte_offset += 4; put_entry(7, e); },
         {"entry 7 ", "not a multiple of 64 (remainder 4)"}},

        // --- check 6: order / overlap ---
        {"D1d-C: entry 5 shape and byte_size doubled (check 4 can't see it)",
         [] {
             IndexEntry e = get_entry(5);
             e.shape[0] *= 2; e.byte_size *= 2;
             put_entry(5, e);
         },
         {"entry 6 (layers.0.attn.out.weight)", "before the previous end 164653376"}},
        {"entry 0 starts inside the index",
         [] { IndexEntry e = get_entry(0); e.byte_offset -= 64; put_entry(0, e); },
         {"entry 0 ", "before the previous end 15680"}},
        {"entry 6 overlaps entry 5",
         [] { IndexEntry e = get_entry(6); e.byte_offset = get_entry(5).byte_offset; put_entry(6, e); },
         {"entry 6 ", "before the previous end"}},

        // --- check 7: bounds (both halves) ---
        {"last entry starts at EOF (second half: size > f.size - off)",
         [last] { IndexEntry e = get_entry(last); e.byte_offset = g_size; put_entry(last, e); },
         {"entry 147 (final_ln.bias)", "runs past file size"}},
        {"last entry starts past EOF (first half: off > f.size)",
         [last] { IndexEntry e = get_entry(last); e.byte_offset = g_size + 64; put_entry(last, e); },
         {"entry 147 ", "runs past file size"}},
        {"2b: offset near 2^64 (subtraction would wrap without the first half)",
         [last] { IndexEntry e = get_entry(last); e.byte_offset = 0xFFFFFFFFFFFFFFC0ull; put_entry(last, e); },
         {"entry 147 ", "offset 18446744073709551552", "runs past file size"}},

        // --- check_shapes: every file below is self-consistent, so validate_index accepts it ---
        {"arch 2", [] { Header h = get_header(); h.arch = 2; put_header(h); }, {"only applies to GPT-2"}},
        {"n_layer 11 with 148 tensors",
         [] { Header h = get_header(); h.n_layer = 11; put_header(h); },
         {"mismatch between n_layer and n_tensors"}},
        {"n_tensors 147 with 12 layers",
         [] { Header h = get_header(); h.n_tensors = 147; put_header(h); },
         {"mismatch between n_layer and n_tensors"}},
        {"header vocab_size wrong",
         [] { Header h = get_header(); h.vocab_size = 50304; put_header(h); },
         {"tensor 0 ", "50304", "50257"}},
        {"header d_model 1024",
         [] { Header h = get_header(); h.d_model = 1024; put_header(h); },
         {"tensor 0 ", "1024", "768"}},
        {"header max_seq_len wrong",
         [] { Header h = get_header(); h.max_seq_len = 2048; put_header(h); },
         {"tensor 1 ", "2048", "1024"}},
        {"S3: header d_ff 2048",
         [] { Header h = get_header(); h.d_ff = 2048; put_header(h); },
         {"tensor 10 ", "2048", "3072"}},
        {"S4: ln1.weight and ln1.bias names swapped (same shape)",
         [] {
             IndexEntry a = get_entry(2), b = get_entry(3);
             std::swap(a.name, b.name);
             put_entry(2, a); put_entry(3, b);
         },
         {"must be layers.0.ln1.weight", "saw layers.0.ln1.bias"}},
        {"S2: entry 4 qkv.weight not transposed",
         [] { IndexEntry e = get_entry(4); std::swap(e.shape[0], e.shape[1]); put_entry(4, e); },
         {"tensor 4 ", "2304", "768"}},
        {"entry 2 is [768, 1] instead of [768]",
         [] { IndexEntry e = get_entry(2); e.ndim = 2; e.shape[1] = 1; put_entry(2, e); },
         {"dimensions of tensor 2 "}},
        {"entry 4 second dim wrong, first dim right",
         [] {
             IndexEntry e = get_entry(4);
             e.shape[1] = 767; e.byte_size = 2304ull * 767 * 4;
             put_entry(4, e);
         },
         {"dimension 1 of tensor 4 ", "768", "767"}},
        {"last entry has the wrong name",
         [last] { IndexEntry e = get_entry(last); e.name[0] = 'X'; put_entry(last, e); },
         {"must be final_ln.bias", "saw Xinal_ln.bias"}},
    };

    int failures = 0;

    // The unmodified file must pass with nothing printed; otherwise every rejection below is meaningless.
    {
        bool ok;
        std::string err = capture_stderr(ok);
        if (ok && err.empty()) {
            std::printf("PASS  pristine file is accepted\n");
        } else {
            std::printf("FAIL  pristine file: ok=%d, stderr: %s\n", ok, err.c_str());
            failures++;
        }
    }

    for (const Case& c : cases) {
        std::memcpy(g_base, pristine.data(), pristine.size());
        c.corrupt();

        bool ok;
        std::string err = capture_stderr(ok);

        const char* missing = nullptr;
        for (const char* s : c.expect) {
            if (err.find(s) == std::string::npos) { missing = s; break; }
        }

        if (!ok && missing == nullptr) {
            std::printf("PASS  %s\n", c.name);
        } else {
            failures++;
            std::printf("FAIL  %s\n", c.name);
            if (ok) std::printf("      loader ACCEPTED the corrupt file\n");
            if (missing) std::printf("      expected \"%s\" in stderr\n", missing);
            std::printf("      stderr: %s", err.empty() ? "(empty)\n" : err.c_str());
        }
    }

    munmap(g_base, g_size);
    std::printf("\n%zu cases + pristine, %d failed\n", cases.size(), failures);
    return failures == 0 ? 0 : 1;
}

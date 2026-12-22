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

    pagedlm::unmap_file(f);

    return 0;
}

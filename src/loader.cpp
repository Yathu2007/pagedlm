#include "loader.h"
#include <cstdio>
#include <fcntl.h>
#include <cerrno>
#include <cstring>
#include <cstddef>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

namespace pagedlm {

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

}

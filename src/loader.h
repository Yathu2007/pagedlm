#pragma once

#include <cstddef>
#include <cstdint>

namespace pagedlm {
    
struct MappedFile { 
    const uint8_t* base;
    size_t size;
};

MappedFile map_file(const char* path);

void unmap_file(MappedFile& f);

}


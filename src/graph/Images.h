#pragma once
#include "graph/Graph.h"

namespace sg {
struct Image {
    unsigned width=0,height=0;
    bool srgb=false;
    std::vector<std::vector<uint8_t>> levels;
    std::map<Path,std::filesystem::file_time_type> sources;
};
Image decode(const std::string& uri);
bool changed(const Image&);
}

#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace sg {
struct Binary {
    std::vector<uint8_t> dxil;
    std::string status;
};

// Invoke on a worker. No device, PSO or descriptor ownership in the cache.
Binary compile(const std::string& source);
}

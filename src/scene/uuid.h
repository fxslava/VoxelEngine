#pragma once
#include <cstdint>
#include <string>

namespace core {
    uint64_t makeUUID();

    std::string uuidToString(uint64_t value);

    uint64_t uuidFromString(const std::string& text);
}

#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace core {
    class IAssetSource {
    public:
        virtual ~IAssetSource() = default;

        virtual std::vector<uint8_t> readRawBytesSync(const std::wstring& path) = 0;
    };

}

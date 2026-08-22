#pragma once
#include "core/iAssetSource.h"

#include <fstream>

namespace editor {
    class EditorAssetSource final : public core::IAssetSource {
    public:
        std::vector<uint8_t> readRawBytesSync(const std::wstring& path) override {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file) return {};

            const std::streamsize size = file.tellg();
            if (size <= 0) return {};

            file.seekg(0, std::ios::beg);

            std::vector<uint8_t> bytes(static_cast<size_t>(size));
            if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) return {};

            return bytes;
        }
    };
}

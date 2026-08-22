#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace compute::svo {
    enum class BitstreamClass : uint8_t {
        Warm = 0,
        Durable,
        Voxelized,
    };

    const char* toString(BitstreamClass cls);

    enum class VoxelStorageMode : uint8_t {
        Compressed = 0,
        Raw,
        Inherit,
    };

    const char* toString(VoxelStorageMode mode);

    class IBitstreamStore {
    public:
        virtual ~IBitstreamStore() = default;

        virtual void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) = 0;

        virtual void put(uint32_t macroIdx, const uint8_t* data, size_t bytes,
                         BitstreamClass cls) {
            (void)cls;
            put(macroIdx, data, bytes);
        }

        virtual const std::vector<uint8_t>* get(uint32_t macroIdx) const = 0;

        virtual bool has(uint32_t macroIdx) const = 0;
        virtual size_t totalBytes() const = 0;
        virtual void clear() = 0;
    };

}

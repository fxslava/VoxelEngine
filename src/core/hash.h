#pragma once
#include <cstdint>
#include <functional>
#include <string>

namespace core {

    // Compile-time FNV-1a over a C string. Used to key shader reflection data by
    // property name (engine_rhi) and to declare material property IDs
    // (engine_renderer), so it lives here rather than in scene/components.h.
    constexpr uint32_t hashString(const char* str) {
        uint32_t hash = 2166136261u;
        while (*str) {
            hash ^= static_cast<uint32_t>(*str++);
            hash *= 16777619u;
        }
        return hash;
    }


    template <class T>
    inline void hash_combine(std::size_t& seed, const T& v) {
        std::hash<T> hasher;
        seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }

    template <class T, class... Rest>
    inline void hash_combine(std::size_t& seed, const T& v, const Rest&... rest) {
        hash_combine(seed, v);
        hash_combine(seed, rest...);
    }

    inline void hash_memory(std::size_t& seed, const void* data, size_t size) {
        const char* ptr = static_cast<const char*>(data);
        for (size_t i = 0; i < size; ++i) {
            hash_combine(seed, ptr[i]);
        }
    }
}
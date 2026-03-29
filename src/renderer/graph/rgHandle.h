#pragma once
#include <cstdint>

namespace renderer {

    class renderGraph; // Forward declaration
    
    struct rgResourceHandle {
        friend class renderGraph;

    private:
        uint32_t id = ~0u;

        explicit rgResourceHandle(uint32_t internal_id) : id(internal_id) {}
    public:
        rgResourceHandle() = default;

        bool isValid() const { return id != ~0u; }
        
        bool operator==(const rgResourceHandle& other) const { return id == other.id; }
        bool operator!=(const rgResourceHandle& other) const { return id != other.id; }
    };

}
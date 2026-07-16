// voxelCodec.h
#pragma once

#include <cstdint>

namespace compute {
// STRICTLY forbid the compiler from inserting padding bytes!
// This guarantees the header sizes match bit-for-bit between CPU and GPU.
#pragma pack(push, 1)

    struct VoxelBitstreamHeader {
        uint32_t chunkCount;      
        uint32_t totalSizeBytes;  
        uint32_t reserved[2];     
    };

    struct VoxelChunkTOCEntry {
        uint32_t chunkX, chunkY, chunkZ;          
        uint32_t dataOffset;      
        uint16_t seedCount;       
        uint16_t payloadCount;    
    };

#pragma pack(pop)
}
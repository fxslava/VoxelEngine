// voxelCodec.h
#pragma once

#include <cstdint>

namespace compute {
// ЖЕСТКО запрещаем компилятору добавлять padding-байты!
// Это гарантирует, что размер заголовков на CPU и GPU совпадает бит в бит.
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
#pragma once

#include <cstdint>

namespace compute {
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
}
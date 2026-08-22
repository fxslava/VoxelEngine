#pragma once

#include "compute/cuda/voxelDecoder.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cudaManager.h"
#include "compute/svo/bitstreamStore.h"
#include "compute/svo/sectorSpace.h"

#include <cstdint>
#include <vector>

namespace compute::svo {
    enum class VoxelStorageMode : uint8_t {
        Compressed = 0,
        Raw,
    };

    void setSectorCodecBypass(bool enabled);

    bool sectorCodecBypassed();

    struct SectorEncodeRequest {
        CUdeviceptr poolBase = 0;

        uint32_t lod = 0;
        uint32_t sectorIndex = 0;

        std::vector<uint32_t> pageIndices;

        uint64_t occupancy = 0;

        BitstreamClass cls = BitstreamClass::Voxelized;

        VoxelStorageMode storage = VoxelStorageMode::Compressed;
    };

    class SectorEncoder {
    public:
        enum class Poll : uint8_t {
            Idle = 0,
            Running,
            Completed,
            Failed,
        };

        bool initialize(CudaManager* cuda);
        void destroy();

        bool isReady() const { return m_cuda != nullptr; }
        bool inFlight() const { return m_stage != Stage::Idle; }

        bool begin(const SectorEncodeRequest& request, CUstream stream);

        Poll poll();

        Poll drain();

        const uint8_t* container() const {
            return m_raw ? m_rawContainer.data() : m_pinnedPayload;
        }
        uint32_t containerBytes() const { return m_payloadBytes; }

        const SectorEncodeRequest& request() const { return m_request; }

        void finish();

        uint64_t encodes() const { return m_encodes; }
        uint64_t chunksEncoded() const { return m_chunksEncoded; }
        uint64_t failures() const { return m_failures; }

    private:
        enum class Stage : uint8_t { Idle = 0, ReadingHeader, ReadingPayload, ReadingRaw };

        bool buildRawContainer();

        CudaManager* m_cuda = nullptr;
        VoxelEncoder m_encoder;

        CUdeviceptr m_dGather = 0;

        Stage m_stage = Stage::Idle;
        SectorEncodeRequest m_request;
        CUevent  m_event = nullptr;
        CUstream m_stream = nullptr;
        uint32_t m_payloadBytes = 0;

        VoxelBitstreamHeader* m_pinnedHeader = nullptr;
        uint32_t* m_pinnedCounters = nullptr;
        uint8_t*  m_pinnedPayload  = nullptr;
        size_t    m_pinnedPayloadCapacity = 0;

        bool m_raw = false;

        std::vector<uint8_t> m_rawContainer;

        uint64_t m_encodes = 0;
        uint64_t m_chunksEncoded = 0;
        uint64_t m_failures = 0;
    };

    class SectorDecoder {
    public:
        bool initialize(CudaManager* cuda);
        void destroy();

        bool isReady() const { return m_cuda != nullptr; }

        bool decode(const uint8_t* container, size_t bytes,
                    CUdeviceptr poolBase, const uint32_t* pageIndices, uint32_t count,
                    CUstream stream);

        uint64_t rawDecodes() const { return m_rawDecodes; }

        uint64_t decodes() const { return m_decodes; }
        uint64_t chunksDecoded() const { return m_chunksDecoded; }
        uint64_t pagesCleared() const { return m_pagesCleared; }

    private:
        bool clearDestinations(CUdeviceptr poolBase, const uint32_t* pageIndices, uint32_t count,
                               CUstream stream);

        bool decodeRaw(const uint8_t* container, size_t bytes,
                       CUdeviceptr poolBase, const uint32_t* pageIndices, uint32_t count,
                       CUstream stream);

        CudaManager* m_cuda = nullptr;
        VoxelDecoder m_decoder;

        CUdeviceptr m_dContainer = 0;
        size_t      m_containerCapacity = 0;

        CUdeviceptr m_dPageIndices = 0;

        uint64_t m_decodes = 0;
        uint64_t m_chunksDecoded = 0;
        uint64_t m_rawDecodes = 0;
        uint64_t m_pagesCleared = 0;
    };

}

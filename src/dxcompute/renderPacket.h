#pragma once
#include "compute/svo/svoWorldConfig.h"
#include "rhi/resources/gpuResource.h"
#include "core/pageIdFeedback.h"
#include "core/virtualResidency.h"
#include <vector>

namespace compute::render {
    struct PageFeedbackBands {
        DirectX::XMFLOAT3 cameraPos{};
        float lodMaxWorld[svo::SVO_MAX_LODS]{};
        uint32_t coarseCascadeMask = (1u << svo::SVO_MAX_LODS) - 1u;
    };
    // The draw packet is read-only to the pipeline. Returned IDs are
    // observations for the next camera sweep and never refer to GPU slots.
    class VoxelRenderManager {
    public:
        struct Range { unsigned lod, first, count, traceOwner=0; };
        svo::SvoWorldConfig world{};
        core::virtualPages::Vista materialVista;
        rhi::gpuBuffer* commands = nullptr;
        D3D12_VERTEX_BUFFER_VIEW view{};
        // Read-only section snapshot, bound to the same fences as view.
        // Face 0 is the infinite section. Faces 1..6 are -X,+X,-Y,+Y,-Z,+Z.
        struct SectionDraw { unsigned srv, first, count, face; };
        std::vector<SectionDraw> sections;
        std::vector<Range> ranges;
        // Optional per-command centers in the same grid as the mesh vertices.
        // The complete ranges remain authoritative for shadows and GI.
        std::vector<DirectX::XMFLOAT3> gridCenters;
        // Only true after the producer has proved identical published layouts
        // in both frame slots, with no admissions, refresh or fallback.
        bool stableCover = false;
        bool clipCamera = false, traceMasks = false;
        uint64_t traceTick = 0;
        unsigned traceResident = 0, traceSelected = 0;
        float focalPixels = 0;
        unsigned albedo = 0, normal = 0;
        // Match the CUDA display controls. Hiding a cascade must leave the
        // vista, admission and meshing untouched while inspecting its seams.
        void setDrawLodMask(unsigned mask) { mask_ = mask; }
        unsigned drawLodMask() const { return mask_; }
        bool drawsLod(unsigned lod) const {
            return lod < svo::SVO_MAX_LODS && (mask_ & (1u << lod)) != 0;
        }
        void setMeshDebugMode(unsigned mode) { debugMode_ = mode; }
        unsigned meshDebugMode() const { return debugMode_; }
        bool isDataReady() const { return commands && !ranges.empty(); }
        const auto& getWorldConfig() const { return world; }
        void resetFeedback() { ++epoch_; ids_.clear(); }
        uint64_t feedbackEpoch() const { return epoch_; }
        bool wantsPageVisibility() const { return feedback_; }
        void enableFeedback(bool on) {
            if (on != feedback_) { feedback_ = on; resetFeedback(); }
        }
        void setFeedbackEye(DirectX::XMFLOAT3 eye) {
            // Match CUDA's voxel-space extraction bands and uniform pitch.
            bands_.cameraPos = eye;
            for (unsigned l=0; l<svo::SVO_MAX_LODS; ++l)
                bands_.lodMaxWorld[l] = world.getVoxelSizeX() *
                    (l+1 == svo::SVO_MAX_LODS ? 1.e9f : float(256u << l));
        }
        const PageFeedbackBands& pageFeedbackBands() const { return bands_; }
        void submitPageVisibility(const uint32_t* ids, uint32_t count) {
            ids_.clear();
            if (feedback_ && ids && count <= core::kPageIdMaxUnique)
                ids_.assign(ids, ids+count);
        }
        void consumeObservations() { ids_.clear(); }
        const std::vector<uint32_t>& observations() const { return ids_; }
    private:
        unsigned mask_ = (1u << svo::SVO_MAX_LODS) - 1u;
        unsigned debugMode_ = 0;
        bool feedback_ = true;
        uint64_t epoch_ = 1;
        PageFeedbackBands bands_;
        std::vector<uint32_t> ids_;
    };
}

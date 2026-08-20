#pragma once
#include "renderer/graph/rgBuilder.h"
#include "rhi/device/d3d12CommandList.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/resources/gpuTexture.h"
#include "rhi/memory/renderTargetManager.h"
#include <string>
#include <vector>
#include <functional>
#include <memory>

namespace renderer {

    class rgExecutionContext {
    public:
        virtual ~rgExecutionContext() = default;
        virtual gpuResource* getResource(rgResourceHandle handle) = 0;
        virtual D3D12_CPU_DESCRIPTOR_HANDLE getDsv(rgResourceHandle handle) = 0;
        virtual D3D12_CPU_DESCRIPTOR_HANDLE getRtv(rgResourceHandle handle) = 0;
        virtual uint32_t getSrvIndex(rgResourceHandle handle) = 0;
        virtual uint32_t getUavIndex(rgResourceHandle handle) = 0;
    };

    struct rgPassBase {
        std::string name;
        virtual ~rgPassBase() = default;
        virtual void execute(rgExecutionContext& ctx, d3d12CommandList& cmdList) = 0;
    };

    template<typename PassData>
    struct rgPass : public rgPassBase {
        PassData data;
        std::function<void(const PassData&, rgExecutionContext&, d3d12CommandList&)> executeFn;

        void execute(rgExecutionContext& ctx, d3d12CommandList& cmdList) override {
            executeFn(data, ctx, cmdList);
        }
    };

    class renderGraph {
    private:
        // The graph never touched the graphicsDevice it used to be handed -- the
        // pointer was only ever null-checked. Passes reach the device through
        // RenderContext, which is where per-frame state belongs; dropping it here
        // is what lets the graph be driven headlessly, with no window and no swap
        // chain, by the descriptor-lifetime tests.
        renderTargetManager* rtManager = nullptr;

        std::vector<std::unique_ptr<rgPassBase>> passes;

        struct VirtualResource {
            std::string name;
            bool isBuffer = false;

            textureDesc tDesc;
            bufferDesc bDesc;
            
            bool isImported = false;
            gpuResource* physicalResource = nullptr;
            D3D12_RESOURCE_STATES currentState = D3D12_RESOURCE_STATE_COMMON;
        };

        struct PassRecord {
            rgPassBase* passPtr = nullptr;
            std::vector<rgResourceHandle> reads;
            std::vector<std::pair<rgResourceHandle, bool>> writesRtv;
            std::vector<rgResourceHandle> readsDepth;
            std::vector<std::pair<rgResourceHandle, bool>> writesDepth;
            std::vector<rgResourceHandle> writesCopyDst;
            std::vector<rgResourceHandle> readsCopySrc;
            std::vector<rgResourceHandle> presents;
            std::vector<rgResourceHandle> shaderResourceOuts;
            std::vector<rgResourceHandle> readsCompute; 
            std::vector<rgResourceHandle> writesCompute;
            std::vector<rgResourceHandle> readsIndirect;
            std::vector<D3D12_RESOURCE_BARRIER> autoBarriers;
        };

        std::vector<VirtualResource> resources;
        std::vector<PassRecord> passRecords;
        PassRecord* currentBuildingPass = nullptr;

        class BuilderImpl : public rgBuilder {
            renderGraph* graph;
        public:
            BuilderImpl(renderGraph* g) : graph(g) {}
            rgResourceHandle createPersistentTexture(const std::string& name, const textureDesc& desc) override;
            rgResourceHandle createTexture(const std::string& name, const textureDesc& desc) override;
            rgResourceHandle createBuffer(const std::string& name, const bufferDesc& desc) override;
            rgResourceHandle importResource(const std::string& name, gpuResource* resource, D3D12_RESOURCE_STATES initialState) override;
            rgResourceHandle getTexture(const std::string& name) override;
            rgResourceHandle getBuffer(const std::string& name) override;
            void read(rgResourceHandle handle) override;
            void writeRenderTarget(rgResourceHandle handle, bool clear = true) override;
            void readDepthStencil(rgResourceHandle handle) override;
            void writeDepthStencil(rgResourceHandle handle, bool clear = true) override;
            void writeCopyDest(rgResourceHandle handle) override;
            void readCopySrc(rgResourceHandle handle) override;
            void setPresentState(rgResourceHandle handle) override;
            void setShaderResourceState(rgResourceHandle handle) override;
            void readCompute(rgResourceHandle handle) override;
            void writeCompute(rgResourceHandle handle) override;
            void readIndirect(rgResourceHandle handle) override;
        } builder;

        class ContextImpl : public rgExecutionContext {
            renderGraph* graph;
        public:
            ContextImpl(renderGraph* g) : graph(g) {}
            gpuResource* getResource(rgResourceHandle handle) override;
            D3D12_CPU_DESCRIPTOR_HANDLE getRtv(rgResourceHandle handle) override;
            D3D12_CPU_DESCRIPTOR_HANDLE getDsv(rgResourceHandle handle) override;
            uint32_t getSrvIndex(rgResourceHandle handle) override;
            uint32_t getUavIndex(rgResourceHandle handle) override;
        } context;

    public:
        renderGraph();
        
        void initialize(renderTargetManager* manager);

        template<typename PassData, typename SetupLambda, typename ExecuteLambda>
        void addPass(const std::string& name, SetupLambda setupFn, ExecuteLambda executeFn) {
            auto pass = std::make_unique<rgPass<PassData>>();
            pass->name = name;
            pass->executeFn = executeFn;

            PassRecord record;
            record.passPtr = pass.get();
            passRecords.push_back(record);
            currentBuildingPass = &passRecords.back();

            setupFn(builder, pass->data);

            currentBuildingPass = nullptr;
            passes.push_back(std::move(pass));
        }

        // ══ RETURNS FALSE WHEN THE FRAME CANNOT BE BUILT ════════════════════
        //
        // Which happens for exactly one reason: a transient this frame declared
        // could not be allocated. That is VRAM exhaustion, and the honest answer
        // to it is to DROP THE FRAME -- not to throw (nothing above catches, so
        // it is a terminate with a stack in the graph rather than at the
        // allocation) and not to carry on (every resource a pass reads would be
        // a null dereference one call deeper).
        //
        // ⚠️ A false return means execute() MUST NOT BE CALLED. clear() still
        // must be, or the next frame declares its passes on top of this one's.
        // Both call sites do exactly that; see them for the shape.
        [[nodiscard]] bool compile();
        void execute(d3d12CommandList* cmdList);
        void clear(); 
        void dumpGraph();
    };

}
#include "renderer/graph/renderGraph.h"
#include <stdexcept>
#include <windows.h>

namespace renderer {

    renderGraph::renderGraph() : builder(this), context(this) {}

    void renderGraph::initialize(graphicsDevice* dev, renderTargetManager* manager) {
        device = dev;
        rtManager = manager;
    }

    rgResourceHandle renderGraph::BuilderImpl::createPersistentTexture(const std::string& name, const textureDesc& desc) {
        managedRenderTarget target = graph->rtManager->getPersistentTarget(desc, name);
        rgResourceHandle handle = importResource(name, target.texture, target.texture->getState());
        
        graph->resources[handle.id].rtvHandle = target.rtv;
        graph->resources[handle.id].srvHandle = target.srv;
        graph->resources[handle.id].uavHandle = target.uav;

        return handle;
    }

    rgResourceHandle renderGraph::BuilderImpl::createTexture(const std::string& name, const textureDesc& desc) {
        uint32_t id = static_cast<uint32_t>(graph->resources.size());
        VirtualResource res;
        res.name = name;
        res.tDesc = desc;
        res.isImported = false;
        graph->resources.push_back(std::move(res));
        return rgResourceHandle(id);
    }

    rgResourceHandle renderGraph::BuilderImpl::createBuffer(const std::string& name, const bufferDesc& desc) {
        uint32_t id = static_cast<uint32_t>(graph->resources.size());
        VirtualResource res;
        res.name = name;
        res.isBuffer = true;
        res.bDesc = desc;
        graph->resources.push_back(std::move(res));
        return rgResourceHandle(id);
    }

    rgResourceHandle renderGraph::BuilderImpl::importResource(const std::string& name, gpuResource* resource, D3D12_RESOURCE_STATES initialState) {
        for (uint32_t i = 0; i < graph->resources.size(); ++i) {
            if (graph->resources[i].name == name) {
                graph->resources[i].physicalResource = resource;
                return rgResourceHandle(i);
            }
        }

        uint32_t id = static_cast<uint32_t>(graph->resources.size());
        VirtualResource res;
        res.name = name;
        res.isImported = true;
        res.physicalResource = resource;
        res.currentState = initialState;
        graph->resources.push_back(std::move(res));
        return rgResourceHandle(id);
    }

    rgResourceHandle renderGraph::BuilderImpl::getTexture(const std::string& name) {
        for (uint32_t i = 0; i < graph->resources.size(); ++i) {
            if (graph->resources[i].name == name && !graph->resources[i].isBuffer) 
                return rgResourceHandle(i);
        }
        throw std::runtime_error("RenderGraph Error: Texture not found: " + name);
    }

    rgResourceHandle renderGraph::BuilderImpl::getBuffer(const std::string& name) {
        for (uint32_t i = 0; i < graph->resources.size(); ++i) {
            if (graph->resources[i].name == name && graph->resources[i].isBuffer) return rgResourceHandle(i);
        }
        throw std::runtime_error("RenderGraph: Buffer not found: " + name);
    }

    void renderGraph::BuilderImpl::read(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->reads.push_back(handle);
    }
    void renderGraph::BuilderImpl::writeRenderTarget(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->writesRtv.push_back(handle);
    }
    void renderGraph::BuilderImpl::writeDepthStencil(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->writesDepth.push_back(handle);
    }
    void renderGraph::BuilderImpl::writeCopyDest(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->writesCopyDst.push_back(handle);
    }
    void renderGraph::BuilderImpl::readCopySrc(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->readsCopySrc.push_back(handle);
    }
    void renderGraph::BuilderImpl::setPresentState(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->presents.push_back(handle);
    }
    void renderGraph::BuilderImpl::readCompute(rgResourceHandle handle) { 
        if (graph->currentBuildingPass) graph->currentBuildingPass->readsCompute.push_back(handle); 
    }
    void renderGraph::BuilderImpl::writeCompute(rgResourceHandle handle) { 
        if (graph->currentBuildingPass) graph->currentBuildingPass->writesCompute.push_back(handle); 
    }

    void renderGraph::compile() {
        if (!device || !rtManager) throw std::runtime_error("RenderGraph not fully initialized");

        for (auto& res : resources) {
            if (!res.isImported && res.physicalResource == nullptr) {
                if (res.isBuffer) {
                    managedBuffer mb = rtManager->acquireBuffer(res.bDesc, res.name);
                    res.physicalResource = mb.buffer;
                    res.srvHandle = mb.srv;
                    res.uavHandle = mb.uav;
                } else {
                    managedRenderTarget target = rtManager->acquire(res.tDesc, res.name);
                    res.physicalResource = target.texture;
                    res.rtvHandle = target.rtv;
                    res.srvHandle = target.srv; 
                }
                res.currentState = res.physicalResource->getState();
            }
        }

        for (auto& record : passRecords) {
            auto transition = [&](rgResourceHandle handle, D3D12_RESOURCE_STATES requiredState) {
                VirtualResource& res = resources[handle.id];
                
                if (res.currentState == D3D12_RESOURCE_STATE_UNORDERED_ACCESS && requiredState == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
                    D3D12_RESOURCE_BARRIER b = {};
                    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                    b.UAV.pResource = res.physicalResource->getNative();
                    record.autoBarriers.push_back(b);
                    return;
                }

                if (res.currentState != requiredState) {
                    D3D12_RESOURCE_BARRIER b = {};
                    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    b.Transition.pResource = res.physicalResource->getNative();
                    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    b.Transition.StateBefore = res.currentState;
                    b.Transition.StateAfter = requiredState;
                    record.autoBarriers.push_back(b);
                    
                    res.currentState = requiredState;
                    res.physicalResource->setState(requiredState);
                }
            };

            for (auto handle : record.reads) transition(handle, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            for (auto handle : record.writesRtv) transition(handle, D3D12_RESOURCE_STATE_RENDER_TARGET);
            for (auto handle : record.writesDepth) transition(handle, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            for (auto handle : record.readsCopySrc) transition(handle, D3D12_RESOURCE_STATE_COPY_SOURCE);
            for (auto handle : record.writesCopyDst) transition(handle, D3D12_RESOURCE_STATE_COPY_DEST);
            for (auto handle : record.presents) transition(handle, D3D12_RESOURCE_STATE_PRESENT);
            for (auto handle : record.readsCompute) transition(handle, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            for (auto handle : record.writesCompute) transition(handle, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
    }

    void renderGraph::execute(d3d12CommandList* cmdList) {
        for (auto& record : passRecords) {
            if (!record.autoBarriers.empty()) {
                cmdList->getGraphicsCommandList()->ResourceBarrier(
                    static_cast<UINT>(record.autoBarriers.size()), 
                    record.autoBarriers.data()
                );
            }

            cmdList->beginEvent(100, 100, 200, record.passPtr->name.c_str());
            record.passPtr->execute(context, *cmdList);
            cmdList->endEvent();
        }
    }

    void renderGraph::clear() {
        for (auto& res : resources) {
            if (!res.isImported && res.physicalResource) {
                if (res.isBuffer) {
                    rtManager->releaseBuffer(static_cast<gpuBuffer*>(res.physicalResource));
                } else {
                    rtManager->release(static_cast<gpuTexture*>(res.physicalResource));
                }
            }
        }
        
        resources.clear();
        passes.clear();
        passRecords.clear();
    }

    static std::string stateToString(D3D12_RESOURCE_STATES state) {
        if (state == D3D12_RESOURCE_STATE_COMMON) return "COMMON";
        if (state == D3D12_RESOURCE_STATE_RENDER_TARGET) return "RENDER_TARGET";
        if (state == D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) return "PIXEL_SHADER_RESOURCE";
        if (state == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) return "COMPUTE_READ (NON_PIXEL)";
        if (state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) return "UAV_WRITE";
        if (state == D3D12_RESOURCE_STATE_DEPTH_WRITE) return "DEPTH_WRITE";
        if (state == D3D12_RESOURCE_STATE_DEPTH_READ) return "DEPTH_READ";
        if (state == D3D12_RESOURCE_STATE_COPY_DEST) return "COPY_DEST";
        if (state == D3D12_RESOURCE_STATE_COPY_SOURCE) return "COPY_SOURCE";
        if (state == D3D12_RESOURCE_STATE_PRESENT) return "PRESENT";
        return std::to_string(state);
    }

    void renderGraph::dumpGraph() {
        std::string log = "\n================ RENDER GRAPH PLAN ================\n";
        for (const auto& record : passRecords) {
            log += "[PASS] " + record.passPtr->name + "\n";
            if (record.autoBarriers.empty()) {
                log += "  (No Barriers Required)\n";
            } else {
                for (const auto& b : record.autoBarriers) {
                    std::string resName = "Unknown";
                    ID3D12Resource* rawRes = (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) ? 
                                              b.Transition.pResource : b.UAV.pResource;
                
                    for (const auto& res : resources) {
                        if (res.physicalResource && res.physicalResource->getNative() == rawRes) {
                            resName = res.name; break;
                        }
                    }

                    if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
                        log += "  [TRANSITION] " + resName + ": " + 
                               stateToString(b.Transition.StateBefore) + " -> " + 
                               stateToString(b.Transition.StateAfter) + "\n";
                    } else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV) {
                        log += "  [UAV SYNC] " + resName + " (Waiting for previous UAV writes)\n";
                    }
                }
            }
        }
        log += "===================================================\n\n";
        OutputDebugStringA(log.c_str());
    }

    gpuResource* renderGraph::ContextImpl::getResource(rgResourceHandle handle) { return graph->resources[handle.id].physicalResource; }
    D3D12_CPU_DESCRIPTOR_HANDLE renderGraph::ContextImpl::getRtv(rgResourceHandle handle) { return graph->resources[handle.id].rtvHandle.cpuHandle; }
    bindlessIndex renderGraph::ContextImpl::getSrv(rgResourceHandle handle) { return graph->resources[handle.id].srvHandle; }
    bindlessIndex renderGraph::ContextImpl::getUav(rgResourceHandle handle) { return graph->resources[handle.id].uavHandle; }
}
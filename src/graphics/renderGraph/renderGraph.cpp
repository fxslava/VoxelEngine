#include "graphics/renderGraph/renderGraph.h"
#include <stdexcept>
#include <windows.h>

namespace graphics {

    renderGraph::renderGraph() : builder(this), context(this) {}

    void renderGraph::initialize(graphicsDevice* dev) {
        device = dev;
    }

    rgResourceHandle renderGraph::BuilderImpl::createTexture(const std::string& name, uint32_t width, uint32_t height, DXGI_FORMAT format) {
        uint32_t id = static_cast<uint32_t>(graph->resources.size());
        VirtualResource res;
        res.name = name;
        res.width = width;
        res.height = height;
        res.format = format;
        res.isImported = false;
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
            if (graph->resources[i].name == name) return rgResourceHandle(i);
        }
        throw std::runtime_error("RenderGraph Error: Resource not found: " + name);
    }

    void renderGraph::BuilderImpl::read(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->reads.push_back(handle);
    }
    void renderGraph::BuilderImpl::writeRenderTarget(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->writesRtv.push_back(handle);
    }
    void renderGraph::BuilderImpl::writeDepthStencil(rgResourceHandle handle) {}
    void renderGraph::BuilderImpl::writeCopyDest(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->writesCopyDst.push_back(handle);
    }
    void renderGraph::BuilderImpl::readCopySrc(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->readsCopySrc.push_back(handle);
    }
    void renderGraph::BuilderImpl::setPresentState(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->presents.push_back(handle);
    }

    void renderGraph::compile() {
        if (!device) throw std::runtime_error("RenderGraph not initialized with device");

        for (auto& res : resources) {
            if (!res.isImported && !res.managedTexture) {
                res.managedTexture = std::make_unique<gpuTexture>();
                res.managedTexture->createTexture2D(
                    device->getAllocator(), res.width, res.height, res.format, 
                    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                );
                res.managedTexture->setName(std::wstring(res.name.begin(), res.name.end()).c_str());
                res.physicalResource = res.managedTexture.get();
                res.currentState = D3D12_RESOURCE_STATE_COMMON;
            }
        }

        for (auto& record : passRecords) {
            auto transition = [&](rgResourceHandle handle, D3D12_RESOURCE_STATES requiredState) {
                VirtualResource& res = resources[handle.id];
                if (res.currentState != requiredState) {
                    D3D12_RESOURCE_BARRIER b = {};
                    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    b.Transition.pResource = res.physicalResource->getNative();
                    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    b.Transition.StateBefore = res.currentState;
                    b.Transition.StateAfter = requiredState;
                    record.autoBarriers.push_back(b);
                    res.currentState = requiredState;
                }
            };

            for (auto handle : record.reads) transition(handle, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            for (auto handle : record.writesRtv) transition(handle, D3D12_RESOURCE_STATE_RENDER_TARGET);
            for (auto handle : record.readsCopySrc) transition(handle, D3D12_RESOURCE_STATE_COPY_SOURCE);
            for (auto handle : record.writesCopyDst) transition(handle, D3D12_RESOURCE_STATE_COPY_DEST);
            for (auto handle : record.presents) transition(handle, D3D12_RESOURCE_STATE_PRESENT);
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
        passes.clear();
        passRecords.clear();
    }

    static std::string stateToString(D3D12_RESOURCE_STATES state) {
        if (state == D3D12_RESOURCE_STATE_COMMON) return "COMMON";
        if (state == D3D12_RESOURCE_STATE_RENDER_TARGET) return "RENDER_TARGET";
        if (state == D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) return "PIXEL_SHADER_RESOURCE";
        if (state == D3D12_RESOURCE_STATE_COPY_DEST) return "COPY_DEST";
        if (state == D3D12_RESOURCE_STATE_COPY_SOURCE) return "COPY_SOURCE";
        if (state == D3D12_RESOURCE_STATE_DEPTH_WRITE) return "DEPTH_WRITE";
        if (state == D3D12_RESOURCE_STATE_PRESENT) return "PRESENT";
        return std::to_string(state);
    }

    void renderGraph::dumpGraph() {
        std::string log = "\n================ RENDER GRAPH PLAN ================\n";
        for (const auto& record : passRecords) {
            log += "[PASS] " + record.passPtr->name + "\n";
            if (record.autoBarriers.empty()) {
                log += "  (No State Transitions Required)\n";
            } else {
                for (const auto& barrier : record.autoBarriers) {
                    if (barrier.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
                        std::string resName = "Unknown";
                        for (const auto& res : resources) {
                            if (res.physicalResource && res.physicalResource->getNative() == barrier.Transition.pResource) {
                                resName = res.name; break;
                            }
                        }
                        log += "  [BARRIER] " + resName + ": " + 
                               stateToString(barrier.Transition.StateBefore) + " -> " + 
                               stateToString(barrier.Transition.StateAfter) + "\n";
                    }
                }
            }
        }
        log += "===================================================\n\n";
        OutputDebugStringA(log.c_str());
    }

    gpuResource* renderGraph::ContextImpl::getResource(rgResourceHandle handle) { return graph->resources[handle.id].physicalResource; }
    D3D12_CPU_DESCRIPTOR_HANDLE renderGraph::ContextImpl::getRtv(rgResourceHandle handle) { return graph->resources[handle.id].rtvHandle.cpuHandle; }
    D3D12_CPU_DESCRIPTOR_HANDLE renderGraph::ContextImpl::getSrv(rgResourceHandle handle) { return graph->resources[handle.id].srvHandle.cpuHandle; }

}
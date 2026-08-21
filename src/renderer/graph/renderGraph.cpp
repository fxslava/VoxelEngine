#include "renderer/graph/renderGraph.h"
#include "core/logger.h"
#include <stdexcept>
#include <windows.h>

namespace renderer {

    renderGraph::renderGraph() : builder(this), context(this) {}

    void renderGraph::initialize(renderTargetManager* manager) {
        rtManager = manager;
    }

    rgResourceHandle renderGraph::BuilderImpl::createPersistentTexture(const std::string& name, const textureDesc& desc) {
        gpuTexture* texture = graph->rtManager->getPersistentTarget(desc, name);

        // A refused allocation. importResource() is given the null and the
        // handle it returns names a resource with no physical backing, which
        // compile() below turns into a dropped frame -- rather than a null
        // dereference right here, which is what `texture->getState()` was.
        if (!texture) {
            LOG_ERROR("[RenderGraph] The persistent target '{}' ({}x{}) could not be allocated; "
                      "this frame will be dropped.", name, desc.width, desc.height);
            return importResource(name, nullptr, D3D12_RESOURCE_STATE_COMMON);
        }

        return importResource(name, texture, texture->getState());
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

    // ⚠️ AN IMPORT MUST CLASSIFY WHAT IT IS HANDED, AND FOR A LONG TIME IT DID
    // NOT. `VirtualResource::isBuffer` defaults to false and only createBuffer()
    // ever set it, so EVERY imported buffer was filed as a texture. Three things
    // read that flag and all three were wrong for imports: getBuffer() could not
    // find them, and getSrvIndex()/getUavIndex() took the texture branch --
    // static_cast<gpuTexture*> over a gpuBuffer, then getUav() on the result.
    //
    // That is a type confusion rather than a bad pointer, which is why it read
    // as `Access violation reading 0xFFFFFFFFFFFFFFFF` and why no null check
    // anywhere on the calling side could have caught it. It went unseen because
    // IndirectVoxelPass, the only importer of buffers until now, reads them back
    // through getResource() and casts them itself; DebugViewPass's Spike view is
    // the first code to ask the graph for an imported buffer's UAV index.
    //
    // dynamic_cast and not a new parameter: gpuResource is polymorphic, every
    // existing call site already passes the concrete type, and a parameter is
    // one more thing four call sites can get wrong.
    rgResourceHandle renderGraph::BuilderImpl::importResource(const std::string& name, gpuResource* resource, D3D12_RESOURCE_STATES initialState) {
        const bool isBuffer = dynamic_cast<gpuBuffer*>(resource) != nullptr;

        for (uint32_t i = 0; i < graph->resources.size(); ++i) {
            if (graph->resources[i].name == name) {
                graph->resources[i].physicalResource = resource;

                // Re-imported every frame, so the classification is refreshed
                // with the pointer rather than left at whatever the first
                // registration guessed. A null re-import keeps the old flag:
                // it says nothing about the type, only that the backing is gone.
                if (resource) graph->resources[i].isBuffer = isBuffer;
                return rgResourceHandle(i);
            }
        }

        uint32_t id = static_cast<uint32_t>(graph->resources.size());
        VirtualResource res;
        res.name = name;
        res.isImported = true;
        res.isBuffer = isBuffer;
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
    void renderGraph::BuilderImpl::writeRenderTarget(rgResourceHandle handle, bool clear) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->writesRtv.push_back({handle, clear});
    }
    void renderGraph::BuilderImpl::readDepthStencil(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->readsDepth.push_back(handle);
    }
    void renderGraph::BuilderImpl::writeDepthStencil(rgResourceHandle handle, bool clear) {
	    if (graph->currentBuildingPass) {
	        graph->currentBuildingPass->writesDepth.push_back({handle, clear});
	    }
	}
    void renderGraph::BuilderImpl::writeCopyDest(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->writesCopyDst.push_back(handle);
    }
    void renderGraph::BuilderImpl::readCopySrc(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->readsCopySrc.push_back(handle);
    }
    void renderGraph::BuilderImpl::setShaderResourceState(rgResourceHandle handle) {
        if (graph->currentBuildingPass) graph->currentBuildingPass->shaderResourceOuts.push_back(handle);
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
    void renderGraph::BuilderImpl::readIndirect(rgResourceHandle handle) {
	    if (graph->currentBuildingPass) graph->currentBuildingPass->readsIndirect.push_back(handle);
	}

    bool renderGraph::compile() {
        if (!rtManager) throw std::runtime_error("RenderGraph not fully initialized");

        for (auto& res : resources) {
            if (!res.isImported && res.physicalResource == nullptr) {
                if (res.isBuffer) {
                    res.physicalResource = rtManager->acquireBuffer(res.bDesc, res.name);
                } else {
                    res.physicalResource = rtManager->acquire(res.tDesc, res.name);
                }

                // ⚠️ ONE RECLAIM, THEN GIVE UP ON THE FRAME. The pool holds every
                // transient from the last kRetentionFrames plus whatever is
                // sitting in the retirement queue waiting on a fence, and under
                // memory pressure that is exactly the memory worth having back.
                // acquire() already does this for DESCRIPTOR pressure; this is
                // the same escalation for VRAM, and it is worth a stall for the
                // same reason -- the alternative is not a slower frame, it is no
                // frame.
                if (!res.physicalResource) {
                    rtManager->flushRetired(/*waitForGpu*/ true);

                    res.physicalResource = res.isBuffer
                        ? static_cast<gpuResource*>(rtManager->acquireBuffer(res.bDesc, res.name))
                        : static_cast<gpuResource*>(rtManager->acquire(res.tDesc, res.name));
                }

                if (!res.physicalResource) {
                    LOG_ERROR("[RenderGraph] '{}' could not be allocated even after reclaiming "
                              "every retired transient. Dropping this frame rather than "
                              "recording passes against a resource that does not exist.",
                              res.name);
                    return false;
                }

                res.currentState = res.physicalResource->getState();
            }

            // An IMPORTED resource can be null too -- createPersistentTexture()
            // above imports a refused allocation deliberately, so that the
            // refusal is handled here rather than at the point it happened.
            if (res.physicalResource == nullptr) {
                LOG_ERROR("[RenderGraph] '{}' was imported without a physical resource. "
                          "Dropping this frame.", res.name);
                return false;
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
            for (const auto& writeOp : record.writesRtv) transition(writeOp.first, D3D12_RESOURCE_STATE_RENDER_TARGET);
            for (auto& writeOp : record.writesDepth) transition(writeOp.first, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            for (auto handle : record.readsDepth) transition(handle, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            for (auto handle : record.readsCopySrc) transition(handle, D3D12_RESOURCE_STATE_COPY_SOURCE);
            for (auto handle : record.writesCopyDst) transition(handle, D3D12_RESOURCE_STATE_COPY_DEST);
            for (auto handle : record.presents) transition(handle, D3D12_RESOURCE_STATE_PRESENT);
            for (auto handle : record.shaderResourceOuts) transition(handle, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            for (auto handle : record.readsCompute) transition(handle, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            for (auto handle : record.writesCompute) transition(handle, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            for (auto handle : record.readsIndirect) transition(handle, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        }

        return true;
    }

    void renderGraph::execute(d3d12CommandList* cmdList) {
        for (auto& record : passRecords) {
            if (!record.autoBarriers.empty()) {
                cmdList->getGraphicsCommandList()->ResourceBarrier(
                    static_cast<UINT>(record.autoBarriers.size()), 
                    record.autoBarriers.data()
                );
            }

            std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> rtvs;
            D3D12_CPU_DESCRIPTOR_HANDLE dsv = {};
            bool hasDsv = false;

            for (auto& writeOp : record.writesRtv) {
                rgResourceHandle handle = writeOp.first;
                bool shouldClear = writeOp.second;
                
                auto* tex = static_cast<gpuTexture*>(resources[handle.id].physicalResource);
                rtvs.push_back(tex->getRtv().cpuHandle);
                
                if (shouldClear) {
                    cmdList->getGraphicsCommandList()->ClearRenderTargetView(
                        tex->getRtv().cpuHandle, resources[handle.id].tDesc.clearColor, 0, nullptr);
                }
            }

			for (auto& writeOp : record.writesDepth) {
			    rgResourceHandle handle = writeOp.first;
			    bool shouldClear = writeOp.second;
			    
			    auto* tex = static_cast<gpuTexture*>(resources[handle.id].physicalResource);
			    dsv = tex->getDsv().cpuHandle;
			    hasDsv = true;
			    
			    if (shouldClear) {
			        cmdList->clearDepthStencil(tex->getDsv(), 1.0f, 0); 
			    }
			}

            for (auto handle : record.readsDepth) {
                auto* tex = static_cast<gpuTexture*>(resources[handle.id].physicalResource);
                dsv = tex->getDsv().cpuHandle;
                hasDsv = true;
            }

            if (!rtvs.empty() || hasDsv) {
                cmdList->getGraphicsCommandList()->OMSetRenderTargets(
                    static_cast<UINT>(rtvs.size()), 
                    rtvs.data(), 
                    FALSE, 
                    hasDsv ? &dsv : nullptr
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
        if (state == D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT) return "INDIRECT_ARGUMENT";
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
        LOG_TRACE("Render Graph Plan:\n{}", log);
    }

    gpuResource* renderGraph::ContextImpl::getResource(rgResourceHandle handle) { 
        return graph->resources[handle.id].physicalResource; 
    }
    
    D3D12_CPU_DESCRIPTOR_HANDLE renderGraph::ContextImpl::getRtv(rgResourceHandle handle) { 
        return static_cast<gpuTexture*>(graph->resources[handle.id].physicalResource)->getRtv().cpuHandle; 
    }
    
    D3D12_CPU_DESCRIPTOR_HANDLE renderGraph::ContextImpl::getDsv(rgResourceHandle handle) { 
        return static_cast<gpuTexture*>(graph->resources[handle.id].physicalResource)->getDsv().cpuHandle; 
    }
    
    // A refused allocation reaches here as a resource with no backing --
    // createPersistentTexture() above says so explicitly and hands the null on.
    // Returning the invalid descriptor index lets the shader read its own "not
    // available" path, which every consumer of these already has, instead of
    // dereferencing null one line later.
    uint32_t renderGraph::ContextImpl::getSrvIndex(rgResourceHandle handle) {
        auto& res = graph->resources[handle.id];
        if (!res.physicalResource) return rhi::bindlessIndex::InvalidIndex;
        if (res.isBuffer) return static_cast<gpuBuffer*>(res.physicalResource)->getSrv().index;
        return static_cast<gpuTexture*>(res.physicalResource)->getSrv().index;
    }

    uint32_t renderGraph::ContextImpl::getUavIndex(rgResourceHandle handle) {
        auto& res = graph->resources[handle.id];
        if (!res.physicalResource) return rhi::bindlessIndex::InvalidIndex;
        if (res.isBuffer) return static_cast<gpuBuffer*>(res.physicalResource)->getUav().index;
        return static_cast<gpuTexture*>(res.physicalResource)->getUav().index;
    }
}
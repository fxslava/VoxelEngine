#include "renderer/graph/renderGraph.h"
#include "core/resourceTrace.h"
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

    rgResourceHandle renderGraph::BuilderImpl::importResource(const std::string& name, gpuResource* resource, D3D12_RESOURCE_STATES initialState) {
        const bool isBuffer = dynamic_cast<gpuBuffer*>(resource) != nullptr;

        for (uint32_t i = 0; i < graph->resources.size(); ++i) {
            if (graph->resources[i].name == name) {
                graph->resources[i].physicalResource = resource;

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

                if (!res.physicalResource) {
                    rtManager->flushRetired( true);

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

        resourceTrace::snapshot([&](std::ostream& out) {
            for (const auto& res : resources)
                out << "binding\t" << static_cast<void*>(res.physicalResource->getNative())
                    << '\t' << res.name << '\t' << res.isImported << '\n';
            unsigned index = 0;
            for (const auto& pass : passRecords) {
                ++index;
                auto edge = [&](rgResourceHandle h, const char* role) {
                    out << "edge\t" << resources[h.id].name << '\t' << index << '\t'
                        << pass.passPtr->name << '\t' << role << '\n';
                };
                for (auto h : pass.reads) edge(h, "readPS");
                for (auto h : pass.readsCompute) edge(h, "readCS");
                for (auto h : pass.readsDepth) edge(h, "readDepth");
                for (auto h : pass.readsCopySrc) edge(h, "readCopy");
                for (auto h : pass.readsIndirect) edge(h, "readIndirect");
                for (auto h : pass.writesCompute) edge(h, "writeCS");
                for (auto h : pass.writesCopyDst) edge(h, "writeCopy");
                for (auto [h, clear] : pass.writesRtv) {
                    if (clear) edge(h, "clear");
                    edge(h, "writeRT");
                }
                for (auto [h, clear] : pass.writesDepth) {
                    if (clear) edge(h, "clear");
                    edge(h, "writeDepth");
                }
                for (auto h : pass.presents) edge(h, "present");
                for (auto h : pass.shaderResourceOuts) edge(h, "transitionSRV");
            }
        });
        return true;
    }

    void renderGraph::execute(d3d12CommandList* cmdList) {
        for (auto& record : passRecords) {
            auto* list = cmdList->getGraphicsCommandList();
            auto* detail = rhi::GpuTimestampProfiler::detail(list);
            const auto setup = detail ? detail->beginZone((record.passPtr->name + " setup").c_str(),list) : -1;
            if (!record.autoBarriers.empty()) {
                vgtrace::barriers(cmdList->getGraphicsCommandList(),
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

            if (detail) detail->endZone(setup,list);
            cmdList->beginEvent(100, 100, 200, record.passPtr->name.c_str());
            {
                // One timestamp pair per pass. The zone brackets the pass's own commands
                // and not its barriers, which are issued above and belong to whoever
                // caused the transition rather than to the pass that has to wait for it.
                PROFILE_GPU_D3D12(gpuProfiler, record.passPtr->name.c_str(),
                                  cmdList->getGraphicsCommandList());
                record.passPtr->execute(context, *cmdList);
            }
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

#include "dxcompute/offlineBake.h"
#include "core/resourceTrace.h"
#include "scene/sceneSerializer.h"
#include "scene/uuid.h"
#include <stdexcept>

namespace dxcompute {
    using namespace compute::svo;
    using Microsoft::WRL::ComPtr;

    bool BakeInput::capture(const entt::registry& scene, uint64_t layer) {
        const auto w = core::SceneSerializer::voxelSettingsOf(scene);
        world = {w.worldMin,w.worldMax,w.gridX,w.gridY,w.gridZ};
        tree.rebuild(scene,csgContextFromSettings(w));
        const auto* node = tree.find(layer);
        if (!node || !node->isProceduralLayer || tree.parentOf(layer) ||
            !computeVoxelizeFootprint(world,SVO_MAX_LODS,tree.influenceBounds(layer),footprint))
            return false;
        for (auto e : scene.view<const core::UUIDComponent,const core::ProceduralLayerComponent>()) {
            if (scene.get<core::UUIDComponent>(e).value != layer) continue;
            source = layer;
            signature = tree.subtreeSignature(source);
            blend = scene.get<core::ProceduralLayerComponent>(e);
            return signature != 0;
        }
        return false;
    }

    bool BakeInput::matches(const entt::registry& scene) const {
        BakeInput now;
        return now.capture(scene,source) && signature == now.signature &&
            world.gridX == now.world.gridX && world.gridY == now.world.gridY && world.gridZ == now.world.gridZ &&
            world.worldMin.x == now.world.worldMin.x && world.worldMin.y == now.world.worldMin.y &&
            world.worldMin.z == now.world.worldMin.z && world.getVoxelSizeX() == now.world.getVoxelSizeX() &&
            blend.layerOrder == now.blend.layerOrder && blend.blendMode == now.blend.blendMode &&
            blend.blendRadius == now.blend.blendRadius;
    }

    namespace {
        void check(HRESULT hr) {
            if (FAILED(hr)) throw std::runtime_error("Offline DX12 failure " + std::to_string(hr));
        }

        // Two CPU-visible copies of a render page are unnecessary here.
        // Consume a batch only on the worker, after its private fence completes.
        constexpr unsigned batchLimit = 16;
        constexpr unsigned stride = 33*33*33;

        ComPtr<ID3D12Resource> buffer(ID3D12Device* device, bool readback) {
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = readback ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC d{};
            d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            d.Width = batchLimit * stride * sizeof(uint32_t);
            d.Height = d.DepthOrArraySize = d.MipLevels = 1;
            d.SampleDesc.Count = 1;
            d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            if (!readback) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            ComPtr<ID3D12Resource> result;
            check(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&d,
                readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON,
                nullptr,IID_PPV_ARGS(&result)));
            resourceTrace::track(result.Get(), "Offline bake");
            return result;
        }
    }

    std::shared_ptr<LayerAsset> bakeLayer(ID3D12Device* device, BakeInput input,
        const std::atomic<bool>& cancel, core::AsyncProgress& progress) {
        if (cancel.load()) return {};
        if (!input.source || !input.target || !input.footprint.valid || !device)
            throw std::invalid_argument("Invalid offline layer");
        Density evaluator;
        evaluator.initializeBake(device,input.world,std::move(input.tree),input.source);
        auto asset = std::make_shared<LayerAsset>();
        asset->temporary = true;
        asset->path = std::filesystem::temp_directory_path() /
            ("dx12-bake-" + core::uuidToString(core::makeUUID()) + ".voxel");
        RawLayerWriter writer(asset->path,input.world,input.target,"Frozen layer");
        writer.setBlend(input.blend.blendMode,input.blend.blendRadius,input.blend.layerOrder);
        writer.setStorage(input.storage);
        const auto& fine = input.footprint.box[0];
        writer.setFootprint(fine.minX,fine.minY,fine.minZ,fine.maxX,fine.maxY,fine.maxZ);

        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> list;
        ComPtr<ID3D12Fence> fence;
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        check(device->CreateCommandQueue(&desc,IID_PPV_ARGS(&queue)));
        check(device->CreateCommandAllocator(desc.Type,IID_PPV_ARGS(&allocator)));
        check(device->CreateCommandList(0,desc.Type,allocator.Get(),nullptr,IID_PPV_ARGS(&list)));
        check(list->Close());
        check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)));
        auto scratch = buffer(device,false);
        auto result = buffer(device,true);
        uint64_t signal = 0, pages = 0;
        const auto total = input.footprint.totalPages();
        std::vector<Page> batch;
        batch.reserve(batchLimit);
        std::array<uint8_t,SVO_PAGE_BYTES> raw{};
        const auto dispatch = [&] {
            if (batch.empty() || cancel.load()) return;
            check(allocator->Reset());
            check(list->Reset(allocator.Get(),nullptr));
            evaluator.record(list.Get(),batch,0,scratch.Get());
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {scratch.Get(),0,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_COPY_SOURCE};
            list->ResourceBarrier(1,&barrier);
            list->CopyBufferRegion(result.Get(),0,scratch.Get(),0,batch.size()*stride*4);
            check(list->Close());
            ID3D12CommandList* lists[]{list.Get()};
            queue->ExecuteCommandLists(1,lists);
            check(queue->Signal(fence.Get(),++signal));
            check(fence->SetEventOnCompletion(signal,nullptr));
            if (fence->GetCompletedValue() == UINT64_MAX) throw std::runtime_error("Bake device removed");
            void* mapped;
            check(result->Map(0,nullptr,&mapped));
            const auto* src = static_cast<const uint32_t*>(mapped);
            for (const auto& page : batch) {
                for (unsigned y=0; y<32; ++y)
                    for (unsigned z=0; z<32; ++z)
                        for (unsigned x=0; x<32; ++x)
                            raw[x+32*z+1024*y] = uint8_t(src[x+33*z+1089*y]);
                writer.add(page,raw.data());
                src += stride;
            }
            const D3D12_RANGE noWrites{};
            result->Unmap(0,&noWrites);
            pages += batch.size();
            progress.setFraction(float(pages)/total);
            batch.clear();
        };

        // Sector-major order makes each container final when the next begins.
        for (unsigned l=0; l<SVO_MAX_LODS; ++l) {
            const auto& b = input.footprint.box[l];
            if (b.empty) continue;
            for (unsigned y=b.minY/4; y<=b.maxY/4; ++y)
                for (unsigned z=b.minZ/4; z<=b.maxZ/4; ++z)
                    for (unsigned x=b.minX/4; x<=b.maxX/4; ++x)
                        for (unsigned i=0; i<64; ++i) {
                            if (cancel.load()) return {};
                            const unsigned px=x*4+i%4, py=y*4+i/16, pz=z*4+(i/4)%4;
                            if (!b.contains(px,py,pz)) continue;
                            batch.push_back({int(px),int(py),int(pz),l,unsigned(batch.size()),0});
                            if (batch.size()==batchLimit) dispatch();
                        }
        }
        dispatch();
        if (cancel.load()) return {};
        writer.finish();
        asset->source = std::make_shared<RawLayer>(asset->path,input.world,input.target);
        if (!asset->source->preflight()) throw std::runtime_error("Offline layer failed validation");
        return cancel.load() ? nullptr : asset;
    }
}

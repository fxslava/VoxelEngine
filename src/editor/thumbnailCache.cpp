#include "editor/thumbnailCache.h"

#include "assets/assetManager.h"
#include "assets/materialLibrary.h"
#include "core/logger.h"
#include "core/renderContracts.h"
#include "scene/sceneComponents.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace DirectX;

namespace {

    // Must match the editor viewport's targets: the PSO is shared with it, and a
    // PSO records the formats it renders to. Drawing into anything else is a
    // validation error, not a mismatch the runtime forgives.
    constexpr DXGI_FORMAT kTargetFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
    constexpr DXGI_FORMAT kDepthFormat  = DXGI_FORMAT_D32_FLOAT;

    // A touch lighter than the viewport's clear, so a preview reads as a tile
    // against the browser's dark panel rather than as a hole in it.
    constexpr float kClearColor[4] = { 0.145f, 0.157f, 0.180f, 1.0f };

    // Three-quarter view, the angle every asset browser shows a model from: it
    // reveals three faces of a box and puts the light across the form rather
    // than flat onto it. Left-handed, so this is the direction the camera looks
    // *along*.
    const XMVECTORF32 kViewDirection = { { { 0.52f, -0.38f, 0.76f, 0.0f } } };

    constexpr float kFieldOfView = 0.6108652f;   // 35 degrees

    // The system cube a material preview is painted onto. Always resident --
    // SystemAssetFactory builds it during renderer startup -- which is what makes
    // material thumbnails appear immediately while mesh thumbnails wait on I/O.
    constexpr const char* kPreviewMeshUri = "sys://meshes/cube";

    struct PreviewBounds {
        XMFLOAT3 center{ 0.0f, 0.0f, 0.0f };
        float radius = 0.87f;   // half-diagonal of a unit cube
    };

    // A procedural asset carries no measured AABB -- registerProceduralAsset has
    // no geometry to measure -- so the handle's bounds are still at their
    // inverted sentinel. Detecting that is cheaper and more honest than teaching
    // every producer to fill them in, and a unit box frames the cube correctly.
    PreviewBounds boundsOf(const core::AssetHandle& handle) {
        PreviewBounds bounds;
        if (!(handle.aabbMax.x >= handle.aabbMin.x)) {
            return bounds;   // inverted or NaN: unmeasured
        }

        const XMVECTOR minimum = XMLoadFloat3(&handle.aabbMin);
        const XMVECTOR maximum = XMLoadFloat3(&handle.aabbMax);

        XMStoreFloat3(&bounds.center, XMVectorScale(XMVectorAdd(minimum, maximum), 0.5f));

        const XMVECTOR extent = XMVectorScale(XMVectorSubtract(maximum, minimum), 0.5f);
        bounds.radius = XMVectorGetX(XMVector3Length(extent));

        if (!(bounds.radius > 0.0001f)) bounds.radius = 0.87f;
        return bounds;
    }
}

namespace editor {

    void ThumbnailCache::initialize(rhi::graphicsDevice* graphicsDevice,
                                    rhi::poolDescriptorAllocator* rtvAllocator,
                                    rhi::poolDescriptorAllocator* dsvAllocator,
                                    rhi::dynamicBufferManager* dynamicBufferManager,
                                    core::AssetManager* assetManager,
                                    core::MaterialLibrary* materialLibrary,
                                    ID3D12PipelineState* meshPipeline,
                                    ID3D12RootSignature* rootSignature) {
        device              = graphicsDevice;
        rtvHeap             = rtvAllocator;
        dsvHeap             = dsvAllocator;
        dynamicBuffers      = dynamicBufferManager;
        assets              = assetManager;
        materials           = materialLibrary;
        meshPso             = meshPipeline;
        globalRootSignature = rootSignature;

        // Allocated up front rather than on the first preview: it is one 256 KiB
        // surface, and creating it lazily would put a resource creation -- which
        // can fail -- in the middle of a recorded command list.
        if (!sharedDepth.createDepthWithViews(device->getNativeDevice(),
                                              device->getAllocator(),
                                              dsvHeap,
                                              kResolution, kResolution,
                                              kDepthFormat)) {
            LOG_WARN("[Editor] Could not allocate the thumbnail depth buffer; "
                     "asset previews will fall back to flat icons.");
            return;
        }
        sharedDepth.setName("EditorThumbnailDepth");
    }

    void ThumbnailCache::destroy() {
        entries.clear();     // each Entry's gpuTexture returns its RTV and allocation
        pending.clear();
        sharedDepth.destroy();
    }

    void ThumbnailCache::invalidate() {
        entries.clear();
        pending.clear();
        budgetWarningLogged = false;
    }

    // ==========================================================================
    // REQUEST
    // ==========================================================================
    ImTextureID ThumbnailCache::request(const std::string& uri, ThumbnailKind kind, bool hovered) {
        if (!device || !assets) return 0;

        // --- textures: no render, just the descriptor they already have --------
        if (kind == ThumbnailKind::Texture) {
            const auto handle = hovered ? assets->loadTextureAsync(uri) : assets->getAsset(uri);
            if (!handle || handle->state.load() != core::AssetState::Ready) return 0;

            const uint32_t index = handle->textureIndex.load();

            // Index 0 is the "nothing bound" sentinel every shader tests for, and
            // the fallback checker sits at whatever index it was allocated -- so
            // a texture reporting 0 has no view of its own to show.
            if (index == 0) return 0;

            return static_cast<ImTextureID>(
                device->getRegistry()->getGpuHandle(rhi::bindlessIndex{ index }).ptr);
        }

        // --- meshes and materials: an off-screen render ------------------------
        //
        // The geometry has to be resident before a target is worth allocating.
        // Hovering is what asks for it to become resident; without that, previews
        // appear only for assets something else already loaded, which is
        // deliberate -- see the header.
        if (kind == ThumbnailKind::Mesh) {
            const auto geometry = hovered ? assets->loadMeshAsync(uri) : assets->getAsset(uri);
            if (!geometry || geometry->state.load() != core::AssetState::Ready) return 0;
        } else if (materials) {
            // Reading the .mat is what makes its maps stream in, so the preview
            // shows the textures rather than bare grey.
            materials->find(uri);
        }

        Entry* entry = acquire(uri);
        if (!entry) return 0;

        if (!entry->ready) {
            if (!entry->queued) {
                entry->queued = true;
                pending.emplace_back(uri, kind);
            }
            return 0;
        }

        return static_cast<ImTextureID>(
            device->getRegistry()->getGpuHandle(entry->target.getSrv()).ptr);
    }

    ThumbnailCache::Entry* ThumbnailCache::acquire(const std::string& uri) {
        const auto existing = entries.find(uri);
        if (existing != entries.end()) {
            return existing->second.get();
        }

        if (entries.size() >= kMaxTargets) {
            // Not evicted, refused. An LRU here would thrash: the browser asks
            // for every visible tile every frame, so the eviction victim is
            // usually something that is about to be asked for again, and each
            // miss costs a full re-render rather than a cache lookup. Refusing
            // leaves the overflow tiles on their flat icons, which is a stable
            // picture rather than a flickering one.
            if (!budgetWarningLogged) {
                budgetWarningLogged = true;
                LOG_INFO("[Editor] Thumbnail budget reached ({} previews); further assets keep "
                         "their flat icons.", kMaxTargets);
            }
            return nullptr;
        }

        if (!sharedDepth.isValid()) return nullptr;

        auto entry = std::make_unique<Entry>();

        D3D12_CLEAR_VALUE clearValue = {};
        clearValue.Format = kTargetFormat;
        std::memcpy(clearValue.Color, kClearColor, sizeof(clearValue.Color));

        const bool created = entry->target.createTexture2DWithViews(
            device->getNativeDevice(),
            device->getAllocator(),
            device->getRegistry(),
            rtvHeap,
            kResolution, kResolution,
            kTargetFormat,
            /*createUAV*/ false,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            &clearValue);

        if (!created) {
            LOG_WARN("[Editor] Could not allocate a thumbnail target for '{}'.", uri);
            return nullptr;
        }

        entry->target.setName("EditorThumbnail");

        return entries.emplace(uri, std::move(entry)).first->second.get();
    }

    // ==========================================================================
    // RENDER
    //
    // Runs inside the frame's command list, before ImGui's draw data is executed.
    // A preview requested this frame is therefore drawn this frame but displayed
    // on the next one -- the browser already recorded its placeholder by the time
    // this runs, and there is no way to reach back into a submitted draw list.
    // One frame of flat icon on first sight is the cost, and it is invisible.
    // ==========================================================================
    void ThumbnailCache::render(rhi::d3d12CommandList& cmdList, uint32_t frameIndex) {
        if (pending.empty() || !meshPso || !device || !globalRootSignature) return;

        // The root signature and heaps are set here rather than inherited from
        // whatever ran before: a pass that depends on another pass's leftover
        // bindings is a bug waiting for someone to reorder them. The viewport
        // pass sets its own again afterwards for the same reason.
        cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(globalRootSignature);
        cmdList.bindGraphicsBindlessHeaps(device->getRegistry()->getHeap());

        uint32_t drawn = 0;
        size_t index = 0;

        while (index < pending.size() && drawn < kRendersPerFrame) {
            const std::string& uri = pending[index].first;
            const ThumbnailKind kind = pending[index].second;

            const auto found = entries.find(uri);
            if (found == entries.end()) {
                // The cache was invalidated between the request and now.
                pending.erase(pending.begin() + static_cast<ptrdiff_t>(index));
                continue;
            }

            Entry& entry = *found->second;
            if (draw(cmdList, frameIndex, uri, kind, entry)) {
                entry.ready = true;
                entry.queued = false;
                pending.erase(pending.begin() + static_cast<ptrdiff_t>(index));
                ++drawn;
                continue;
            }

            // Still streaming. Left in the queue and stepped over, so one asset
            // that never arrives cannot block the ones behind it.
            ++index;
        }
    }

    bool ThumbnailCache::draw(rhi::d3d12CommandList& cmdList,
                              uint32_t frameIndex,
                              const std::string& uri,
                              ThumbnailKind kind,
                              Entry& entry) {
        const std::string geometryUri = (kind == ThumbnailKind::Mesh) ? uri : kPreviewMeshUri;

        const auto geometry = assets->getAsset(geometryUri);
        if (!geometry || geometry->state.load() != core::AssetState::Ready) return false;
        if (geometry->indexCount == 0 || geometry->vbView.BufferLocation == 0) return false;

        // --- target -----------------------------------------------------------
        cmdList.transitionBarrier(&entry.target, D3D12_RESOURCE_STATE_RENDER_TARGET);
        cmdList.clearRenderTarget(entry.target.getRtv(), kClearColor);
        cmdList.clearDepthStencil(sharedDepth.getDsv());

        D3D12_CPU_DESCRIPTOR_HANDLE rtv = entry.target.getRtv().cpuHandle;
        D3D12_CPU_DESCRIPTOR_HANDLE dsv = sharedDepth.getDsv().cpuHandle;
        cmdList.getGraphicsCommandList()->OMSetRenderTargets(1, &rtv, FALSE, &dsv);

        const D3D12_VIEWPORT viewport = {
            0.0f, 0.0f,
            static_cast<float>(kResolution), static_cast<float>(kResolution),
            0.0f, 1.0f
        };
        const D3D12_RECT scissor = {
            0, 0, static_cast<LONG>(kResolution), static_cast<LONG>(kResolution)
        };
        cmdList.getGraphicsCommandList()->RSSetViewports(1, &viewport);
        cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &scissor);

        cmdList.setPipelineState(meshPso);
        cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        // --- camera -------------------------------------------------------------
        //
        // Framed from the asset's own bounds, so a 0.2 m bolt and a 40 m building
        // both fill the tile. Pulling back by radius / sin(halfFov) is the exact
        // distance at which the bounding sphere touches the frustum walls; the
        // extra 12% is the margin that keeps the silhouette off the edge.
        const PreviewBounds bounds = boundsOf(*geometry);

        const XMVECTOR forward  = XMVector3Normalize(kViewDirection);
        const XMVECTOR center   = XMLoadFloat3(&bounds.center);
        const float    distance = bounds.radius / std::sin(kFieldOfView * 0.5f) * 1.12f;

        const XMVECTOR eye = XMVectorSubtract(center, XMVectorScale(forward, distance));

        const XMMATRIX view = XMMatrixLookAtLH(eye, center, g_XMIdentityR1);

        // The near plane is pushed as far out as the geometry allows and the far
        // plane kept tight around it, which is what stops a large asset -- where
        // `distance` is big -- from spending its whole depth range on empty space.
        const XMMATRIX projection = XMMatrixPerspectiveFovLH(
            kFieldOfView, 1.0f,
            (std::max)(0.01f, distance - bounds.radius * 2.0f),
            distance + bounds.radius * 3.0f);

        const XMMATRIX model = XMMatrixIdentity();

        renderer::SceneData sceneData = {};
        sceneData.model   = XMMatrixTranspose(model);
        sceneData.view    = XMMatrixTranspose(view);
        sceneData.proj    = XMMatrixTranspose(projection);
        sceneData.mvp     = XMMatrixTranspose(XMMatrixMultiply(view, projection));
        sceneData.prevMvp = sceneData.mvp;

        const rhi::dynamicAllocation sceneAlloc =
            dynamicBuffers->allocate(frameIndex, sizeof(renderer::SceneData), 256);
        std::memcpy(sceneAlloc.cpuAddress, &sceneData, sizeof(sceneData));
        cmdList.bindGraphicsSceneData(sceneAlloc.gpuAddress);

        // --- material -----------------------------------------------------------
        renderer::MaterialData materialData = {};
        if (kind == ThumbnailKind::Material && materials) {
            if (const core::MaterialAsset* material = materials->find(uri)) {
                materialData = materials->bake(*material);
            }
        }

        if (materialData.albedoTexIdx == 0) {
            // A mesh preview, or a material that could not be read. Plain white
            // through the studio rig shows the form, which is what a mesh
            // thumbnail is for -- the asset's own textures are not known here,
            // since a glTF's materials are not part of what AssetManager loads.
            materialData.albedoColor  = { 0.78f, 0.79f, 0.82f, 1.0f };
            materialData.roughness    = 0.55f;
            materialData.metallic     = 0.0f;
            materialData.occlusion    = 1.0f;
            materialData.albedoTexIdx = assets->getFallbackTextureIndex();
        }

        const rhi::dynamicAllocation materialAlloc =
            dynamicBuffers->allocate(frameIndex, sizeof(renderer::MaterialData), 256);
        std::memcpy(materialAlloc.cpuAddress, &materialData, sizeof(materialData));
        cmdList.bindGraphicsMaterialData(materialAlloc.gpuAddress);

        renderer::PushConstants constants = {};
        cmdList.pushGraphicsConstants(constants);   // extraData 0: never "selected"

        cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &geometry->vbView);
        cmdList.getGraphicsCommandList()->IASetIndexBuffer(&geometry->ibView);
        cmdList.getGraphicsCommandList()->DrawIndexedInstanced(geometry->indexCount, 1, 0, 0, 0);

        cmdList.transitionBarrier(&entry.target, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        return true;
    }
}

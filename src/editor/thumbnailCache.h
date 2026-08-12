#pragma once
#include "rhi/device/d3d12CommandList.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/resources/gpuTexture.h"

#include <imgui.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace core {
    class AssetManager;
    class MaterialLibrary;
}

namespace editor {

    // What a preview should be made of. The browser decides this from the file
    // extension; the cache decides how to draw it.
    enum class ThumbnailKind : uint8_t {
        Texture,    // the image itself, sampled straight from its bindless SRV
        Mesh,       // an off-screen render of the geometry
        Material    // an off-screen render of the system cube wearing the material
    };

    // ==========================================================================
    // THUMBNAIL CACHE
    //
    // Turns an asset URI into an ImTextureID the Content Browser can hand to
    // ImGui::Image(). Two very different mechanisms behind one call:
    //
    //   * A texture already has a shader-resource view in the bindless heap --
    //     the same heap ImGui samples from -- so its preview costs nothing but
    //     the descriptor lookup. No copy, no second resource, no render.
    //
    //   * A mesh or a material has no image at all, so one is made: a 256x256
    //     off-screen target, drawn once with the editor's own mesh shader and
    //     then left alone. The result is a normal SRV, which is why both kinds
    //     can come back through the same ImTextureID and the browser never has
    //     to know which it got.
    //
    // Nothing here is a cooked-thumbnail database and nothing is written to
    // disk. Previews are rebuilt per session, which is the right trade while the
    // project has no import step: a .thumbcache would need invalidating against
    // source timestamps, and that is a whole subsystem to avoid re-rendering a
    // few dozen 256-pixel squares.
    //
    // ---- COST CONTROL -------------------------------------------------------
    //
    // Two limits, both load-bearing:
    //
    //   * At most kRendersPerFrame targets are drawn per frame, so scrolling a
    //     large folder cannot spike the frame -- the grid fills in over the next
    //     few frames instead, which is what every DCC browser does.
    //
    //   * At most kMaxTargets targets exist at once. 256x256 RGBA8 is 256 KiB
    //     each, and each one also holds an RTV, so an unbounded cache over a
    //     large project would quietly consume both VRAM and the RTV heap this
    //     was given a fixed slice of.
    //
    // A mesh is also only rendered once its geometry is already resident. The
    // cache never triggers a load on its own except for the tile under the
    // cursor: reading every glTF in a folder to draw thumbnails is a real cost
    // (seconds of I/O and hundreds of MB) and it should not happen because
    // somebody opened a panel.
    // ==========================================================================
    class ThumbnailCache {
    public:
        static constexpr uint32_t kResolution     = 256;
        static constexpr uint32_t kMaxTargets     = 48;
        static constexpr uint32_t kRendersPerFrame = 2;

        /// `meshPipeline` is the editor viewport's mesh PSO, and `rootSignature`
        /// the global one it was built against. Both are reused rather than
        /// duplicated so a preview is shaded exactly the way the viewport shades
        /// the same asset -- which is the only way a thumbnail is a preview
        /// rather than a second opinion. The PSO records its render target
        /// formats, so the targets allocated here must match the viewport's; see
        /// EditorRenderer, which owns both.
        void initialize(rhi::graphicsDevice* device,
                        rhi::poolDescriptorAllocator* rtvAllocator,
                        rhi::poolDescriptorAllocator* dsvAllocator,
                        rhi::dynamicBufferManager* dynamicBufferManager,
                        core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        ID3D12PipelineState* meshPipeline,
                        ID3D12RootSignature* rootSignature);

        void destroy();

        /// The preview for `uri`, or 0 while there is not one yet -- the caller
        /// draws its own placeholder for that frame. Queues the work as a side
        /// effect, so a tile that returns 0 today returns a descriptor within a
        /// few frames.
        ///
        /// `hovered` is what licenses a load: it is the difference between "the
        /// user is pointing at this" and "this happens to be on screen".
        ImTextureID request(const std::string& uri, ThumbnailKind kind, bool hovered);

        /// Draws the queued previews. Must be called inside a recorded frame,
        /// before the ImGui draw data that samples them is executed.
        void render(rhi::d3d12CommandList& cmdList, uint32_t frameIndex);

        /// Forgets every preview, so the next request() rebuilds it. The Content
        /// Browser's Rescan calls this: a material whose file changed on disk
        /// would otherwise keep showing the old sphere forever.
        void invalidate();

    private:
        struct Entry {
            rhi::gpuTexture target;
            bool ready = false;      // target has been drawn at least once
            bool queued = false;     // waiting in `pending`
        };

        /// Allocates the 256x256 target for `uri`, or null when the budget is
        /// spent or the allocation failed.
        Entry* acquire(const std::string& uri);

        /// Renders one entry. False when the asset it needs is not resident, in
        /// which case the request stays queued for a later frame.
        bool draw(rhi::d3d12CommandList& cmdList,
                  uint32_t frameIndex,
                  const std::string& uri,
                  ThumbnailKind kind,
                  Entry& entry);

        rhi::graphicsDevice* device = nullptr;
        rhi::poolDescriptorAllocator* rtvHeap = nullptr;
        rhi::poolDescriptorAllocator* dsvHeap = nullptr;
        rhi::dynamicBufferManager* dynamicBuffers = nullptr;
        core::AssetManager* assets = nullptr;
        core::MaterialLibrary* materials = nullptr;
        ID3D12PipelineState* meshPso = nullptr;
        ID3D12RootSignature* globalRootSignature = nullptr;

        // One depth buffer shared by every preview. They are drawn one at a time
        // into identically sized targets and nothing reads the depth afterwards,
        // so a buffer each would be 48 copies of a scratch surface.
        rhi::gpuTexture sharedDepth;

        // unique_ptr because gpuTexture owns a D3D12MA allocation and frees its
        // descriptors from its destructor: the node has to keep the same address
        // for the life of the entry, and the type must never be copied.
        std::unordered_map<std::string, std::unique_ptr<Entry>> entries;

        // URIs waiting to be drawn, with the kind they were requested as.
        std::vector<std::pair<std::string, ThumbnailKind>> pending;

        bool budgetWarningLogged = false;
    };
}

#pragma once
#include "scene/sceneComponents.h"

#include <DirectXMath.h>
#include <entt/entt.hpp>
#include <nlohmann/json.hpp>
#include <atomic>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace core { class AssetManager; class MaterialLibrary; }

namespace compute::svo {
    class CsgTree;
}

namespace editor {
#ifdef VOXEL_DX12_ONLY
    inline constexpr bool kProceduralEditor = true;
#else
    inline constexpr bool kProceduralEditor = false;
#endif

    class EditorScene {
    public:
        EditorScene();

        ~EditorScene();

        EditorScene(const EditorScene&) = delete;
        EditorScene& operator=(const EditorScene&) = delete;

        void initialize(core::AssetManager* assetManager, core::MaterialLibrary* materialLibrary);

        void refreshCsgTree() const;

        const compute::svo::CsgTree& csgTree() const { return *csgTreeState; }

        entt::registry& registry() { return world; }
        const entt::registry& registry() const { return world; }

        entt::entity selection() const { return selected; }
        void select(entt::entity entity, bool toggle=false);
        bool isSelected(entt::entity entity) const;
        bool locked(entt::entity entity) const;
        std::vector<uint64_t> selectedIds() const;
        std::vector<uint64_t> selectedLayers() const;
        void clearSelection() { selected = entt::null; selectionSet.clear(); }
        bool hasSelection() const { return selected != entt::null && world.valid(selected); }

        uint64_t uuidOf(entt::entity entity) const;

        entt::entity findByUUID(uint64_t uuid) const;

        entt::entity instantiateMesh(const std::string& meshUri,
                                     const std::string& displayName,
                                     const DirectX::XMFLOAT3& position);

        entt::entity createEmpty(const std::string& displayName,
                                 const DirectX::XMFLOAT3& position);

        entt::entity instantiateRock(const std::string& displayName,
                                     const DirectX::XMFLOAT3& position);

        entt::entity instantiateSphere(const std::string& displayName,
                                       const DirectX::XMFLOAT3& position);

        entt::entity instantiateCave(const std::string& displayName,
                                     const DirectX::XMFLOAT3& position);

        entt::entity instantiateCsgOperator(core::VoxelBlendMode op,
                                            const std::string& displayName,
                                            const DirectX::XMFLOAT3& position);

        entt::entity instantiateProceduralLayer(core::VoxelBlendMode blend,
                                                const std::string& displayName,
                                                uint64_t content = 0);

        entt::entity wrapInProceduralLayer(entt::entity node);

        entt::entity instantiateCsgPrimitive(core::VoxelPrimitiveKind kind,
                                             const std::string& displayName,
                                             const DirectX::XMFLOAT3& position);

        entt::entity ensureTerrainCanvasNode();

        entt::entity terrainCanvasNode() const;

        entt::entity duplicate(entt::entity source);
        void destroyEntity(entt::entity entity);
        void clear();

        struct CsgDeletion {
            std::vector<entt::entity> entities;

            entt::entity slotHolder = entt::null;
        };

        CsgDeletion planCsgDeletion(entt::entity root) const;

        void destroyEntityTree(entt::entity root);

        entt::entity csgSlotHolderOf(uint64_t uuid) const;

        void clearCsgSlotsNaming(entt::entity holder, const std::vector<entt::entity>& removed);

        void resolveAssets();

        void refreshAssetsFor(entt::entity entity);

        bool hasPendingAssets() const;


        // Capture runs on the scene owner. File workers only receive immutable
        // source references or a private candidate registry.
        using LayerWriter = std::function<bool(const std::filesystem::path&)>;
        using CaptureLayers = std::function<LayerWriter(const entt::registry&)>;
        using LoadLayers = std::function<bool(entt::registry&, const std::filesystem::path&)>;
        void setLayerSaveHook(CaptureLayers hook) { captureLayers = std::move(hook); }
        void setLayerLoadHook(LoadLayers hook) { loadLayers = std::move(hook); }

        void setPrepareEditsHook(std::function<bool()> hook) { prepareEdits = std::move(hook); }

        void setPreSaveHook(std::function<void(entt::registry&)> hook) {
            preSave = std::move(hook);
        }

        void setPostLoadHook(std::function<void(entt::registry&, const std::string&)> hook) {
            postLoad = std::move(hook);
        }

        bool saveToFile(const std::string& path);
        bool loadFromFile(const std::string& path);

        // Synchronous wrappers and menu actions share one transaction path.
        bool fileBusy() const { return fileTask.valid(); }
        void beginOpen(const std::string& path);
        void beginSave(const std::string& path);
        bool pollFileTask(); // true only when a new scene replaced the old one
        void finishFileTask(); // join at shutdown before releasing backend resources
        void cancelFileTask();
        bool canAddNodes(unsigned count, bool primitive) const;
        const std::string& diagnostic() const { return message; }
        void dismissDiagnostic() { message.clear(); }
        void setDiagnostic(std::string text) { message = std::move(text); }

        const std::string& currentPath() const { return scenePath; }
        uint64_t editVersion() const { return editSerial; }
        bool isDirty() const { return dirty; }
        void markDirty() { dirty = true; ++editSerial; }

        void captureSnapshot();

        void restoreSnapshot();

        bool boundingSphere(entt::entity entity,
                            DirectX::XMFLOAT3& outCenter,
                            float& outRadius) const;

        std::string displayName(entt::entity entity) const;

    private:
        void requestReferencedAssets();
        void finishLoad(const std::string& path);

        struct FileResult {
            std::string path;
            std::string error;
            std::unique_ptr<entt::registry> loaded;
            nlohmann::json recipe = nullptr;
            std::string snapshot;
            std::string warning;
        };
        static FileResult readProcedural(const std::string& path, const LoadLayers& layers,
                                         const std::atomic<bool>& cancel);
        bool acceptResult(FileResult result);
        CaptureLayers captureLayers;
        LoadLayers loadLayers;
        std::shared_ptr<std::atomic<bool>> cancelFile;
        uint64_t fileGeneration = 0;
        std::future<FileResult> fileTask;
        uint64_t fileSerial = 0;
        uint64_t editSerial = 0;
        std::string message;

        entt::registry world;
        core::AssetManager* assets = nullptr;

        core::MaterialLibrary* materials = nullptr;

        entt::entity selected = entt::null;
        std::vector<entt::entity> selectionSet;

        std::unique_ptr<compute::svo::CsgTree> csgTreeState;

        std::function<bool()> prepareEdits;
        std::function<void(entt::registry&)> preSave;

        std::string scenePath;

        std::function<void(entt::registry&, const std::string&)> postLoad;
        std::string snapshot;

        uint64_t snapshotSelectionUuid = 0;

        bool dirty = false;
    };
}

#include "core/assetInput.h"
#include "core/vgTrace.h"
#include "dxcompute/density.h"
#include "core/resourceTrace.h"
#include "dxcompute/dispatchPages.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/splineUpload.h"
#include "compute/svo/rockContracts.h"
#include "core/logger.h"
#include "scene/sceneSerializer.h"
#include "scene/uuid.h"
#include "editor/sceneEdits.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <io.h>
#include <stdexcept>
#include <tuple>
#include <mutex>

namespace dxcompute {
    using namespace compute::svo;
    using Microsoft::WRL::ComPtr;

    namespace {
        struct Job {
            int x, y, z;
            unsigned slot;
            float step;
            unsigned program, layers, layerCount;
        };
        struct Blend {
            unsigned mode;
            float radius;
            unsigned pages[8];
        };
        // A virtual row selects one contributor per halo owner. Their
        // independent sparse stacks may have different orders and kinds.
        constexpr unsigned VirtualRow = 0xfffffffeu;
        struct TerrainInput {
            TerrainKind kind;
            TerrainOp op;
            float bottom;
        };
        static_assert(sizeof(TerrainInput) == 12 && TerrainMaxLayers == 16);
        static_assert(sizeof(Job) == 32 && sizeof(Blend) == 40);
        static_assert(kDensityIsovalue == 127 && kDensityBandVoxels == 2);
        static_assert(kCsgMaxOps == 128 && kCsgMaxStack == 8);
        static_assert(Density::MaxPrimitives == kCsgMaxLeaves);

        std::string checkSources(const entt::registry& scene, const core::GlobalVoxelSettings& settings) {
            const auto view = scene.view<const core::VoxelLayerComponent>();
            if (view.size() > 16 || Density::sources(scene).size() != view.size())
                return "Missing or incompatible frozen voxel files (maximum 16 layers)";
            if (!settings.heightmapUri.empty() || !scene.view<const core::VoxelHeightmapComponent>().empty())
                return "The DX12 procedural editor does not support heightmaps";
            // Mesh instances belong to GeometryPass. They have no density
            // input, so their presence must not reject save, refresh or picking.
            if (const auto* sculpt = scene.ctx().find<core::SculptLayerData>(); sculpt && !sculpt->deltas.empty())
                return "The DX12 procedural editor does not support sculpt data";
            if (!settings.gridX || !settings.gridY || !settings.gridZ ||
                !(settings.worldMax.x > settings.worldMin.x) ||
                !(settings.worldMax.y > settings.worldMin.y) ||
                !(settings.worldMax.z > settings.worldMin.z))
                return "Invalid voxel grid or world dimensions";
            if (scene.view<const core::VoxelNodeComponent>().size() > 2048)
                return "DX12 import exceeds the 2048 node inspection limit";

            const auto unbound = [&scene](auto component) {
                for (auto e : scene.view<const decltype(component)>())
                    if (!scene.all_of<core::VoxelNodeComponent>(e)) return true;
                return false;
            };
            if (unbound(core::VoxelMeshComponent{}) || unbound(core::VoxelSphereComponent{}) || unbound(core::VoxelRockComponent{}) ||
                unbound(core::VoxelCaveComponent{}) || unbound(core::VoxelBoxComponent{}) ||
                unbound(core::VoxelCylinderComponent{}) || unbound(core::VoxelCapsuleComponent{}) ||
                unbound(core::VoxelConeComponent{}) || unbound(core::VoxelTorusComponent{}) || unbound(core::VoxelSplineComponent{}))
                return "A legacy modifier has no CSG node. Convert the scene to procedural layers first";
            return {};
        }

        // Oversized legacy scenes can use an associative minimum only when
        // every reachable instruction is a hard union. Keep the existing
        // instruction, stack and authoring limits on all general programs.
        bool sphereUnion(const CsgTree& tree) {
            if (tree.nodeCount()>2048 || tree.roots().size()!=1 || tree.layerStack().size()!=1 ||
                tree.roots().front()!=tree.layerStack().front()) return false;
            const auto* root=tree.find(tree.roots().front());
            if (!root || !root->isProceduralLayer || !root->layerContent) return false;
            unsigned leaves=0;
            for (const auto& n:tree.nodes()) {
                if (n.profileOnly || n.isGroup || n.op!=core::VoxelBlendMode::Union) return false;
                if (n.isPrimitive) {
                    if (n.kind!=core::VoxelPrimitiveKind::Sphere || ++leaves>1024) return false;
                } else if (n.isOperator) {
                    if (!n.operandA || !n.operandB) return false;
                } else if (n.uuid!=root->uuid) return false;
            }
            return leaves && tree.nodeCount()==2*leaves;
        }

        std::string checkProgram(const CsgTree& tree) {
            if (!tree.rejected().empty()) return "Invalid or excessively deep CSG hierarchy";
            unsigned primitives = 0;
            for (const auto& node : tree.nodes()) {
                if (node.isPrimitive) ++primitives;
                if (node.kind == core::VoxelPrimitiveKind::Mesh && node.effectiveEnabled && !node.mesh)
                    return "Missing or invalid Mesh Solid asset or transform";
                // The tree drops duplicate claims and self-cycles when assigning
                // parents. Never feed an excluded edge to the recursive compiler.
                for (auto child : {node.operandA, node.operandB, node.layerContent})
                    if (child && tree.parentOf(child) != node.uuid)
                        return "Invalid child reference in CSG hierarchy";
                if (node.operandA && node.operandA == node.operandB)
                    return "A CSG operand cannot occupy both slots";
            }
            if (tree.nodeCount()>Density::MaxNodes || primitives>Density::MaxPrimitives) {
                if (sphereUnion(tree)) return {};
                return "DX12 general CSG supports up to 128 nodes and 32 primitives";
            }
            if (compileCsgProgram(tree, tree.worldBounds(), 0, true).overflowed)
                return "CSG expression exceeds the eight-slot evaluation stack. Reduce right-nested subtractions";
            return {};
        }

        void check(HRESULT hr, const char* operation, ID3DBlob* errors = nullptr) {
            if (SUCCEEDED(hr)) return;
            std::string message = std::string(operation) + " failed (" + std::to_string(hr) + ")";
            if (errors)
                message.append(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
            throw std::runtime_error(message);
        }

        // All offsets in the command stream, including the eight halo pointers,
        // are byte offsets from the same root SRV. Zero is reserved for absent data.
        unsigned append(std::vector<uint8_t>& bytes, const void* src, size_t count) {
            if (bytes.size() + count > UINT32_MAX) throw std::runtime_error("Density upload overflow");
            const auto offset = static_cast<unsigned>(bytes.size());
            const auto* begin = static_cast<const uint8_t*>(src);
            bytes.insert(bytes.end(), begin, begin + count);
            return offset;
        }
    }

    static VoxelChunkKey haloKey(const Page& p, int h) {
        return {p.lod, p.x + (h & 1), p.y + ((h >> 2) & 1), p.z + ((h >> 1) & 1)};
    }

    static uint64_t sampleRevision(VoxelDataProvider* edits, const Page& p, int owners, bool terrain) {
        uint64_t legacy = 0, atlas = 0;
        if (edits) for (int h = 0; h < owners; ++h) {
            const auto key = haloKey(p,h);
            legacy = std::max(legacy, edits->revision(key));
            if (terrain) atlas = std::max(atlas, edits->terrain().revision(key));
        }
        return legacy + atlas;
    }

    uint64_t Density::revision(const Page& p) const {
        return sampleRevision(edits_, p, 8, true);
    }

    bool Density::stage(const Page& p, uint64_t& revision, bool includeHalo, bool wait, bool includeTerrain) {
        if (auto old = staged_.find(p.slot); old != staged_.end()) {
            terrainBytes_ -= old->second.terrainBytes;
            staged_.erase(old);
        }
        revision = 0;
        if (!edits_ && layers_.empty()) return true;
        const auto start = edits_ ? edits_->generation() : 0;
        auto* terrain = edits_ && includeTerrain ? &edits_->terrain() : nullptr;
        const auto startTerrain = terrain ? terrain->viewGeneration() : 0;
        const int owners = includeHalo ? 8 : 1;
        revision = sampleRevision(edits_, p, owners, includeTerrain);
        Snapshot snapshot;
        snapshot.key = haloKey(p,0);
        snapshot.sectors.resize(layers_.size());
        bool pending = false;
        for (int h = 0; h < owners; ++h) {
            const auto key = haloKey(p,h);
            if (terrain) {
                auto& stack = snapshot.terrain[h];
                const auto status = terrain->read(key, stack, wait);
                if (status == VoxelRead::Failed || stack.size() > TerrainMaxLayers)
                    throw std::runtime_error("Invalid virtual terrain page or layer count");
                if (status == VoxelRead::Pending) pending = true;
                for (auto& contribution : stack) {
                    if (!contribution || contribution->bytes.size() !=
                        (contribution->desc.kind == TerrainKind::Height ? 4096u : 65536u))
                        throw std::runtime_error("Invalid virtual terrain payload");
                    snapshot.terrainBytes += contribution->bytes.size() + sizeof(TerrainInput);
                }
                // The largest single job (8 owners x 16 masked bricks)
                // always fits. Defer subsequent jobs to the next tick.
                if (terrainBytes_ + snapshot.terrainBytes > TerrainStageLimit) return false;
            }
            if (edits_ && edits_->contains(key)) {
                snapshot.bytes[h].resize(SVO_PAGE_BYTES);
                uint64_t version = 0;
                const auto status = wait ? edits_->readBlocking(key, snapshot.bytes[h].data(), &version)
                                         : edits_->read(key, snapshot.bytes[h].data(), &version);
                if (status != VoxelRead::Ready) pending = true;
                continue;
            }
            // Retain every contributing immutable page until the upload copy.
            for (size_t i = 0; i < layers_.size(); ++i) {
                auto& dest = snapshot.sectors[i][h];
                const auto& layer = *layers_[i]->source;
                const auto status = wait ? layer.readBlocking(p, h, dest) : layer.read(p, h, dest);
                if (status == VoxelRead::Failed) throw std::runtime_error("Invalid stored layer sector");
                if (status == VoxelRead::Pending) pending = true;
            }
        }
        // Unrelated commits must never starve an otherwise ready page.
        if (pending) return false;
        if (((edits_ && start != edits_->generation()) ||
             (terrain && startTerrain != terrain->viewGeneration())) &&
            revision != sampleRevision(edits_, p, owners, includeTerrain)) return false;
        if (revision || !layers_.empty()) {
            terrainBytes_ += snapshot.terrainBytes;
            staged_[p.slot] = std::move(snapshot);
        }
        return true;
    }

    void Density::stageBakeBase(const Page& page, const uint8_t* samples) {
        clearStaging();
        auto& snapshot=staged_[page.slot];
        snapshot.key=haloKey(page,0);
        snapshot.bytes[0].assign(samples,samples+SVO_PAGE_BYTES);
    }

    bool Density::occupied(const Page& p, bool includeSolid) const {
        if (p.lod >= SVO_MAX_LODS) return false;
        // Revisions include tombstones. Only active contributors can
        // nominate a cell when Vista asks about its camera coverage.
        if (edits_) {
            // A section through a homogeneous height column still needs
            // the density slot, even if MC emits no exterior triangles.
            if (includeSolid && edits_->terrain().occupied(haloKey(p,0))) return true;
            if (edits_->terrain().mayCross(haloKey(p,0))) return true;
            for (int h = 0; h < 8; ++h)
                if (edits_->contains(haloKey(p,h))) return true;
        }
        const auto query = csgCoarseQueryBounds(config_, p.x, p.y, p.z, p.lod);
        if (boundsOverlap(live_, query)) {
            const int span = static_cast<int>(coarseGroupSpan(p.lod));
            const auto group = coarseGroupOf(p.x * span, p.y * span, p.z * span, p.lod,
                                              config_.gridX, config_.gridY, config_.gridZ);
            if (group.valid && spatial_.isBuilt() && spatial_.mayHoldGeometry(p.lod, group.index)) return true;
            // The index aggregates exact cells. Coarse taps straddle their
            // faces, so a nominally empty cell can still sample a neighbour.
            // Check the compiler's padded box against the live
            // leaves rather than traversing a coarse cell's entire fine grid.
            if (!spatial_.isBuilt() || (p.lod > 0 && group.valid)) {
                if (tree_.hasCanvasLayer()) return true;
                for (const auto& node : tree_.nodes()) {
                    if (!spatial_.isBuilt() && node.isPrimitive && !node.profileOnly && !node.sweep)
                        return true; // preserve the conservative fallback for nested smooth joins
                    if (!node.isPrimitive || !boundsOverlap(tree_.influenceBounds(node.uuid),query)) continue;
                    if (!node.sweep || node.sweep->intersects(
                            mapBox(tree_.globalTransform(node.uuid)->worldToObject,query),node.sweepBand)) return true;
                }
            }
        }
        for (auto& layer : layers_)
            if (layer->source->occupied(p, includeSolid)) return true;
        return false;
    }

    void Density::rebuildIndex() {
        // The shared CSR index uses one offset per fine cell. Bound rebuild work
        // on the editor thread. Larger grids query the leaves and spline BVHs.
        constexpr size_t maxCells = 128u * 20 * 128;
        const auto cells = size_t(config_.gridX) * config_.gridY * config_.gridZ;
        if (!live_.isEmpty() && cells <= maxCells)
            spatial_.build(tree_, config_, {}, 0);
        else
            spatial_.clear();
    }

    std::string Density::unsupportedReason(const entt::registry& scene) {
        const auto settings = core::SceneSerializer::voxelSettingsOf(scene);
        if (auto reason = checkSources(scene, settings); !reason.empty()) return reason;
        CsgTree tree;
        tree.rebuild(scene, csgContextFromSettings(settings));
        return checkProgram(tree);
    }

    void Density::initialize(ID3D12Device* device, const entt::registry& scene) {
        settings_ = core::SceneSerializer::voxelSettingsOf(scene);
        if (auto reason = checkSources(scene, settings_); !reason.empty()) throw std::runtime_error(reason);
        config_ = {settings_.worldMin, settings_.worldMax, settings_.gridX, settings_.gridY, settings_.gridZ};
        tree_.rebuild(scene, csgContextFromSettings(settings_));
        if (auto reason = checkProgram(tree_); !reason.empty()) throw std::runtime_error(reason);
        bounds_ = live_ = tree_.worldBounds();
        tree_.clearDirty();
        layers_ = sources(scene,true);
        updateBounds();
        rebuildIndex();
        createPipeline(device);
    }

    WorldBounds Density::refresh(const entt::registry& scene, std::vector<WorldBounds>* regions) {
        if (regions) regions->clear();
        const auto settings = core::SceneSerializer::voxelSettingsOf(scene);
        const auto reject = [this](const std::string& reason) {
            if (reason != lastError_) LOG_WARN("[DX12] Keeping the last valid CSG scene. {}", reason);
            lastError_ = reason;
            return WorldBounds{};
        };
        if (auto reason = checkSources(scene, settings); !reason.empty()) return reject(reason);

        const auto equal = [](DirectX::XMFLOAT3 a, DirectX::XMFLOAT3 b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        };
        const bool resized = settings.gridX != config_.gridX || settings.gridY != config_.gridY ||
                             settings.gridZ != config_.gridZ || !equal(settings.worldMin, config_.worldMin) ||
                             !equal(settings.worldMax, config_.worldMax);

        // Retain the last accepted snapshot until the new expression fits the
        // shader. The previous signatures also make deletions dirty on rebuild.
        auto candidate = tree_;
        candidate.rebuild(scene, csgContextFromSettings(settings));
        auto layers = sources(scene,true);
        const bool changed = layers != layers_;
        if (!resized && !changed && candidate.version() == tree_.version() && candidate.rejected().empty()) {
            // Budget and streaming settings do not participate in the CSG
            // signature. Accept them without dirtying the density volume.
            settings_ = settings;
            lastError_.clear();
            return {};
        }
        if (auto reason = checkProgram(candidate); !reason.empty()) return reject(reason);
        lastError_.clear();
        settings_ = settings;
        config_ = {settings_.worldMin, settings_.worldMax, settings_.gridX, settings_.gridY, settings_.gridZ};
        const auto oldBounds = bounds_;
        // A root mask also clips sparse provider pages outside the live
        // and frozen hulls. Only changing the mask stack requires a global
        // refresh. Moving its shape touches the old and new footprints.
        const bool maskChanged = tree_.stackMaskSignature() != candidate.stackMaskSignature();
        if (resized || changed) resetStreaming();
        tree_ = std::move(candidate);
        bounds_ = live_ = tree_.worldBounds();
        layers_ = std::move(layers);
        updateBounds();
        const auto dirty = maskChanged ? WorldBounds{config_.worldMin, config_.worldMax}
                         : resized || changed ? boundsHull(oldBounds, bounds_)
                                              : tree_.dirtyWorldBox();
        if (regions && !maskChanged && !resized && !changed)
            *regions=tree_.dirtyRects();
        tree_.clearDirty();
        rebuildIndex();
        return dirty;
    }

    void Density::initialize(ID3D12Device* device, const std::filesystem::path& scene) {
        if (!core::SceneSerializer::loadFromFile(registry_, scene.string()))
            throw std::runtime_error("Failed to load " + scene.string());
        const auto directory = editor::editDirectory(scene);
        if (directory.empty()) throw std::runtime_error("Missing scene generation");
        if (std::filesystem::exists(directory / "edits.vxd") ||
            std::filesystem::exists(core::assetInput(directory / "terrain.vta"))) {
            auto edits = editor::openEditsIn(directory);
            if (!editor::bindEditGrid(edits,core::SceneSerializer::voxelSettingsOf(registry_)))
                throw std::runtime_error("Invalid edit journal or incompatible grid");
            std::ifstream input(scene,std::ios::binary);
            if(!input || !editor::loadLayerSettings(edits,nlohmann::json::parse(input)))
                throw std::runtime_error("Invalid voxel layer properties");
            setProvider(edits.get());
            registry_.ctx().insert_or_assign(std::move(edits));
        }
        if (!loadLayers(registry_, directory))
            throw std::runtime_error("Invalid voxel layer files");
        initialize(device, registry_);
    }

    LayerAsset::~LayerAsset() {
        source.reset();
        if (temporary) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }

    LayerSet Density::sources(const entt::registry& scene,bool visibleOnly) {
        const auto edits=visibleOnly ? editor::editsOf(scene) : nullptr;
        LayerSet result;
        if (auto* assets = scene.ctx().find<LayerSet>()) {
            for (const auto& asset : *assets) {
                for (auto e : scene.view<const core::VoxelLayerComponent,const core::UUIDComponent>()) {
                    if (scene.get<core::VoxelLayerComponent>(e).source == core::VoxelLayerSource::Frozen &&
                        scene.get<core::UUIDComponent>(e).value == asset->source->header().uuid) {
                        if(!edits || edits->terrain().layerSettings(asset->source->header().uuid).visible)
                            result.push_back(asset);
                        break;
                    }
                }
            }
        }
        if(result.size()>1) {
            auto properties=edits ? edits->terrain().layerOverrides() : std::map<uint64_t,TerrainLayerSettings>{};
            auto key=[&](const auto& asset) {
                const auto& h=asset->source->header();
                auto it=properties.find(h.uuid);
                return std::make_pair(it==properties.end() ? h.order : it->second.order.value_or(h.order),h.uuid);
            };
            std::sort(result.begin(),result.end(),[&](auto& a,auto& b){ return key(a)<key(b); });
        }
        return result;
    }

    bool Density::loadLayers(entt::registry& scene, const std::filesystem::path& dir) {
        const auto w = core::SceneSerializer::voxelSettingsOf(scene);
        const SvoWorldConfig grid{w.worldMin,w.worldMax,w.gridX,w.gridY,w.gridZ};
        LayerSet assets;
        for (auto e : scene.view<core::VoxelLayerComponent>()) {
            if (assets.size() >= 16 || !scene.all_of<core::UUIDComponent>(e) || dir.empty() ||
                scene.get<core::VoxelLayerComponent>(e).source != core::VoxelLayerSource::Frozen) return false;
            const auto id = scene.get<core::UUIDComponent>(e).value;
            auto asset = std::make_shared<LayerAsset>();
            asset->path = core::assetInput(dir / (core::uuidToString(id) + ".voxel"));
            asset->source = std::make_shared<RawLayer>(asset->path,grid,id);
            if (!asset->source->preflight()) return false;
            assets.push_back(std::move(asset));
        }
        // Scene-open worker only. Validate the roots through the same bounded
        // CPU caches used by both consumers. No GPU slots, ledger or timestamps.
        // This leaves the first coarse cover available on a cold activation.
        auto edits = editor::editsOf(scene);
        std::array<uint8_t, SVO_PAGE_BYTES> scratch;
        for (unsigned l=0; l<SVO_MAX_LODS; ++l) {
            const auto g = coarseGridFor(w.gridX,w.gridY,w.gridZ,l);
            if (g.cells() > 8) continue;
            for (unsigned y=0;y<g.y;++y) for (unsigned z=0;z<g.z;++z) for (unsigned x=0;x<g.x;++x) {
                Page p{int(x),int(y),int(z),l,0,0};
                const auto key = haloKey(p,0);
                if (edits && edits->contains(key)) {
                    if (edits->readBlocking(key,scratch.data()) != VoxelRead::Ready) return false;
                    continue;
                }
                for (auto& asset : assets) {
                    RawLayer::Snapshot snapshot;
                    if (asset->source->readBlocking(p,0,snapshot) == VoxelRead::Failed) return false;
                }
            }
        }
        scene.ctx().insert_or_assign(std::move(assets));
        return true;
    }

    Density::LayerWriter Density::saveLayers(const entt::registry& scene) {
        auto assets = sources(scene);
        if (assets.size() != scene.view<const core::VoxelLayerComponent>().size())
            return [](const auto&){ return false; };
        if (assets.empty()) return {};
        return [files=std::move(assets)](const std::filesystem::path& dir) {
            std::error_code ec;
            std::filesystem::create_directories(dir,ec);
            if (ec) return false;
            for (const auto& asset : files) {
                const auto dest = dir / (core::uuidToString(asset->source->header().uuid) + ".voxel");
                const auto attributes=GetFileAttributesW(dir.c_str());
                if (attributes!=INVALID_FILE_ATTRIBUTES && (attributes&FILE_ATTRIBUTE_COMPRESSED)) {
                    // CopyFile can reserve the uncompressed length up front. Stream into
                    // the private NTFS generation so compression applies as we append.
                    std::ifstream source(asset->path,std::ios::binary);
                    if (!source) return false;
                    std::vector<char> buffer(1024*1024);
                    uint64_t copied=0;
                    while (source) {
                        // Closing each extent releases the NTFS reservation for
                        // uncompressed writes. Flush alone keeps that reservation.
                        FILE* raw=nullptr;
                        if (_wfopen_s(&raw,dest.c_str(),copied ? L"ab" : L"wbx")) {
                            LOG_ERROR("[Layers] Cannot open snapshot at byte {} (errno {})",copied,errno);
                            return false;
                        }
                        std::unique_ptr<FILE,decltype(&std::fclose)> output(raw,&std::fclose);
                        for (int i=0;i<32 && source;++i) {
                            source.read(buffer.data(),buffer.size());
                            const auto n=size_t(source.gcount());
                            if (std::fwrite(buffer.data(),1,n,raw)!=n) {
                                LOG_ERROR("[Layers] Snapshot failed at byte {} (errno {})",copied,errno);
                                return false;
                            }
                            copied+=n;
                        }
                        if (std::fflush(raw) || _commit(_fileno(raw)) || std::fclose(output.release()))
                            return false;
                    }
                    if (!source.eof() || source.bad() || copied!=std::filesystem::file_size(asset->path))
                        return false;
                } else if (!std::filesystem::copy_file(asset->path,dest,ec)) {
                    LOG_ERROR("[Layers] Snapshot copy failed for {} ({})",dest.string(),ec.message());
                    return false;
                }
            }
            return true;
        };
    }

    void Density::updateBounds() {
        for (const auto& layer : layers_) {
            const auto& d = layer->source->header();
            const auto m = config_.worldMin;
            const float size = SVO_PAGE_DIM * config_.getVoxelSizeX();
            bounds_ = boundsHull(bounds_, {
                {m.x + size*d.minCx, m.y + size*d.minCy, m.z + size*d.minCz},
                {m.x + size*(d.maxCx + 1), m.y + size*(d.maxCy + 1), m.z + size*(d.maxCz + 1)}});
        }
    }

    void Density::captureContact(const entt::registry& scene, const CsgTree* model) {
        settings_ = core::SceneSerializer::voxelSettingsOf(scene);
        if (auto reason = checkSources(scene, settings_); !reason.empty()) throw std::runtime_error(reason);
        config_ = {settings_.worldMin, settings_.worldMax, settings_.gridX, settings_.gridY, settings_.gridZ};
        if (model) tree_ = *model;
        else tree_.rebuild(scene, csgContextFromSettings(settings_));
        tree_.detachRegistry();
        bounds_ = live_ = tree_.worldBounds();
        layers_ = sources(scene, true);
        updateBounds();
    }

    void Density::prepareContact(ID3D12Device* device) {
        if (auto reason = checkProgram(tree_); !reason.empty()) throw std::runtime_error(reason);
        createPipeline(device);
    }

    void Density::initializeBake(ID3D12Device* device, const SvoWorldConfig& world,
                                 CsgTree tree, uint64_t layer) {
        config_ = world;
        tree_ = std::move(tree);
        bakeLayer_ = layer;
        bounds_ = live_ = tree_.influenceBounds(layer);
        createPipeline(device);
    }

    void Density::createPipeline(ID3D12Device* device) {
        device_ = device;
        static std::mutex guard;
        static std::unordered_map<ID3D12Device*, std::weak_ptr<Program>> programs;
        std::lock_guard lock(guard);
        auto& cached = programs[device];
        if ((program_ = cached.lock())) return;
        program_ = std::make_shared<Program>();
        D3D12_ROOT_PARAMETER params[3]{};
        // Raw root addresses have no size. Give the driver the exact valid
        // range of both streams, including the final halo of the last job.
        D3D12_DESCRIPTOR_RANGE ranges[2]{};
        for(unsigned i=0;i<2;++i) {
            ranges[i].RangeType=i ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
            ranges[i].NumDescriptors=1;
            params[i].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[i].DescriptorTable={1,&ranges[i]};
        }
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[2].Constants.Num32BitValues = 16;
        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 3;
        desc.pParameters = params;
        ComPtr<ID3DBlob> blob, errors;
        auto hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors);
        check(hr, "Density root signature", errors.Get());
        check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                          IID_PPV_ARGS(&program_->root)), "Create density root signature");
        wchar_t exe[32768];
        const auto length = GetModuleFileNameW(nullptr, exe, 32768);
        if (!length || length >= 32768) throw std::runtime_error("Cannot locate density shader");
        const auto shader = std::filesystem::path(exe).parent_path() / "shaders" / "computeDensity.hlsl";
        const D3D_SHADER_MACRO flags[] = {
            {"LIVE_CSG", "1"},
            {"FILTER_CSG", "1"},
            {"ISOLITH_FLAT_GROUPS", flatGroups() ? "1" : "0"}, {}};
        hr = D3DCompileFromFile(shader.c_str(), flags, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                "Generate", "cs_5_1", D3DCOMPILE_ENABLE_STRICTNESS, 0, &blob, &errors);
        check(hr, "Compile density shader", errors.Get());
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = program_->root.Get();
        pso.CS = {blob->GetBufferPointer(), blob->GetBufferSize()};
        check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&program_->pipeline)), "Density pipeline");
        // The Mountain warm-up dispatch needs only packed layer bytes.
        // Exclude the unrelated CSG interpreter, spline traversal, smooth
        // stencil and virtual terrain decoders from this permutation.
        const D3D_SHADER_MACRO frozenFlags[] = {
            {"LIVE_CSG","0"}, {"FROZEN_ONLY","1"},
            {"ISOLITH_FLAT_GROUPS",flatGroups() ? "1" : "0"}, {}};
        hr=D3DCompileFromFile(shader.c_str(),frozenFlags,D3D_COMPILE_STANDARD_FILE_INCLUDE,
                              "Generate","cs_5_1",D3DCOMPILE_ENABLE_STRICTNESS,0,&blob,&errors);
        check(hr,"Compile frozen density shader",errors.Get());
        pso.CS={blob->GetBufferPointer(),blob->GetBufferSize()};
        check(device->CreateComputePipelineState(&pso,IID_PPV_ARGS(&program_->frozen)), "Frozen density pipeline");
        cached = program_;
    }

    uint64_t Density::uploadBytes() const {
        uint64_t size = 0;
        for (const auto& upload : uploads_) if (upload) size += upload->GetDesc().Width;
        return size;
    }

    void Density::record(ID3D12GraphicsCommandList* list, const std::vector<Page>& batch,
                         unsigned frameIndex, ID3D12Resource* density, DensityDab dab,
                         const SmoothInput* smooth) {
        if (frameIndex >= uploads_.size() || batch.size() > 65535)
            throw std::invalid_argument("Invalid density batch");
        auto& upload = uploads_[frameIndex];
        // Only this upload slot is known to have retired. Drop a previous
        // world's large layer staging buffer here, even for an empty scene.
        if (trimOnReuse_[frameIndex]) {
            if (upload && upload->GetDesc().Width > D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)
                upload.Reset();
            trimOnReuse_[frameIndex] = false;
        }
        if (batch.empty()) { clearStaging(); return; }
        const UINT64 outputBytes=density->GetDesc().Width;
        constexpr UINT stride=33*33*33*sizeof(UINT);
        if(outputBytes>UINT32_MAX || (smooth && smooth->output>=outputBytes/stride))
            throw std::invalid_argument("Invalid density output range");
        bool frozen=!smooth && !dab.reuseFine && dab.radius==0;
        std::vector<uint8_t> bytes(sizeof(Job) * batch.size());
        std::unordered_map<const uint8_t*, unsigned> uploaded;
        SplineUpload splines;
        unsigned maxNodes = 0;
        size_t sweepBytes = 0;
        std::vector<Blend> blends;
        for (size_t n = 0; n != batch.size(); ++n) {
            const auto& p = batch[n];
            if (p.slot>=outputBytes/stride) throw std::invalid_argument("Density slot outside UAV");
            if (p.lod >= SVO_MAX_LODS) throw std::invalid_argument("Invalid density cascade");
            const float step = coarseWorldStep(config_.getVoxelSizeX(), p.lod);
            Job job{p.x, p.y, p.z, p.slot, step, 0, 0, 0};
            if (dab.reuseFine && p.lod == 0) {
                // Offset one cannot name an aligned layer table. Keep the loop
                // bound zero even for speculatively executed shader loads.
                job.layers = 1;
                std::memcpy(bytes.data() + n * sizeof(Job), &job, sizeof(job));
                continue;
            }
            const auto staged = staged_.find(p.slot);
            if (staged != staged_.end() && !(staged->second.key == haloKey(p,0)))
                throw std::runtime_error("Stale density staging slot");
            // An authoring job consumes only the 32^3 interior. A committed
            // override already contains the composed base at this cascade.
            const bool replaced = dab.radius > 0 && staged != staged_.end() &&
                                  !staged->second.bytes[0].empty();
            if (includeProcedural_ && !replaced && (!live_.isEmpty() || tree_.stackMaskSignature())) {
                auto program = compileCsgProgram(tree_, csgCoarseQueryBounds(config_, p.x, p.y, p.z, p.lod),
                                                 bakeLayer_, !bakeLayer_);
                if (program.overflowed) {
                    if (!sphereUnion(tree_) || (bakeLayer_ && bakeLayer_!=tree_.roots().front()))
                        throw std::runtime_error("Page exceeds DX12 CSG program limits");
                    // Reuse ordinary compiler culling, hierarchy transforms and
                    // leaf validation. Zero instructions identifies a compact
                    // sphere list. The header counts only page-local leaves.
                    const auto query=csgCoarseQueryBounds(config_,p.x,p.y,p.z,p.lod);
                    std::vector<CsgLeaf> leaves;
                    for (const auto& node:tree_.nodes()) {
                        if (!node.isPrimitive || !boundsOverlap(tree_.influenceBounds(node.uuid),query)) continue;
                        const auto leaf=compileCsgProgram(tree_,query,node.uuid,false);
                        if (leaf.overflowed || leaf.leafCount()>1)
                            throw std::runtime_error("Invalid union leaf");
                        if (leaf.leafCount()) leaves.push_back(leaf.program.leaves[0]);
                    }
                    if (!leaves.empty()) {
                        CsgProgramHeader header{};
                        header.leafCount=uint16_t(leaves.size());
                        header.programBytes=uint32_t(sizeof(header)+leaves.size()*sizeof(CsgLeaf));
                        job.program=append(bytes,&header,sizeof(header));
                        append(bytes,leaves.data(),leaves.size()*sizeof(CsgLeaf));
                    }
                } else if (!program.isBaseOnly && !program.isEmpty) {
                    job.program = append(bytes, &program.program, program.program.header.programBytes);
                    const auto before = bytes.size();
                    splines.relocate(bytes,job.program,tree_,program.program);
                    if (traceDensityDispatches) {
                        sweepBytes += bytes.size()-before;
                        for (unsigned i=0; i<program.program.header.leafCount; ++i) {
                            const auto& leaf = program.program.leaves[i];
                            if (leaf.shapeOp==CSG_OP_PUSH_SPLINE)
                                maxNodes=std::max(maxNodes,unsigned(tree_.nodes().at(leaf._pad).sweep->nodes().size()));
                        }
                    }
                }
            }
            blends.clear();
            for (size_t i = 0; staged != staged_.end() && !replaced && i < staged->second.sectors.size(); ++i) {
                const auto& header = layers_[i]->source->header();
                Blend blend{static_cast<unsigned>(header.blend), header.blendRadius, {}};
                bool any = false;
                for (unsigned h = 0; h != 8; ++h) {
                    const auto& retained = staged->second.sectors[i][h];
                    if (!retained) continue;
                    const auto* src = retained->data();
                    auto [it, inserted] = uploaded.try_emplace(src, 0);
                    if (inserted) it->second = append(bytes, src, SVO_PAGE_BYTES);
                    blend.pages[h] = it->second;
                    any = true;
                }
                if (any || header.blend == core::VoxelBlendMode::Intersect) blends.push_back(blend);
            }
            if (auto it = staged_.find(p.slot); it != staged_.end()) {
                Blend overridePage{UINT32_MAX, 0, {}};
                for (unsigned h = 0; h < 8; ++h) {
                    const auto& data = it->second.bytes[h];
                    if (!data.empty()) overridePage.pages[h] = append(bytes, data.data(), data.size());
                }
                blends.push_back(overridePage);
                const auto& stacks = it->second.terrain;
                for (size_t layer = 0; layer < TerrainMaxLayers; ++layer) {
                    Blend row{VirtualRow, 0, {}};
                    bool any = false;
                    for (unsigned h = 0; h < 8; ++h) {
                        if (layer >= stacks[h].size()) continue;
                        const auto& tile = *stacks[h][layer];
                        auto [dest, first] = uploaded.try_emplace(tile.bytes.data(), 0);
                        if (first) {
                            const TerrainInput header{tile.desc.kind, tile.desc.op, tile.desc.bottom};
                            dest->second = append(bytes, &header, sizeof(header));
                            append(bytes, tile.bytes.data(), tile.bytes.size());
                        }
                        row.pages[h] = dest->second;
                        any = true;
                    }
                    if (!any) break;
                    frozen=false;
                    blends.push_back(row);
                }
            }
            if(job.program) frozen=false;
            if (!blends.empty()) {
                job.layers = append(bytes, blends.data(), blends.size() * sizeof(Blend));
                job.layerCount = static_cast<unsigned>(blends.size());
            }
            std::memcpy(bytes.data() + n * sizeof(Job), &job, sizeof(job));
        }

        unsigned stencil = 0;
        if (smooth) {
            unsigned indices[10] = {smooth->output};
            std::copy_n(smooth->neighbors,6,indices+1);
            for (unsigned i=0; i<3; ++i)
                if (smooth->previous[i]) indices[7+i] = append(bytes,smooth->previous[i],1024);
            stencil = append(bytes,indices,sizeof(indices));
        }
        clearStaging();
        if (!upload || upload->GetDesc().Width < bytes.size()) {
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_UPLOAD;
            heap.CreationNodeMask = heap.VisibleNodeMask = 1;
            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Width = (bytes.size() + 65535ull) & ~65535ull;
            desc.Height = desc.SampleDesc.Count = desc.DepthOrArraySize = desc.MipLevels = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            check(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload)), "Density upload");
            resourceTrace::track(upload.Get(), "Density upload");
            upload->SetName(L"CSG, frozen, VXD and virtual terrain staging");
        }
        D3D12_RANGE noReads{};
        void* mapped;
        check(upload->Map(0, &noReads, &mapped), "Map density upload");
        std::memcpy(mapped, bytes.data(), bytes.size());
        const D3D12_RANGE written{0, bytes.size()};
        upload->Unmap(0, &written);
        auto& views=views_[frameIndex];
        if(!views) {
            D3D12_DESCRIPTOR_HEAP_DESC desc{};
            desc.Type=D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            desc.NumDescriptors=2;
            desc.Flags=D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            check(device_->CreateDescriptorHeap(&desc,IID_PPV_ARGS(&views)),"Density views");
            views->SetName(L"Fenced density inputs and pool");
        }
        // The caller retired this upload slot before staging. Only its
        // descriptor pair can be written here. Other lists keep their views.
        auto cpu=views->GetCPUDescriptorHandleForHeapStart();
        auto gpu=views->GetGPUDescriptorHandleForHeapStart();
        const auto increment=device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format=DXGI_FORMAT_R32_TYPELESS;
        srv.ViewDimension=D3D12_SRV_DIMENSION_BUFFER;
        srv.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Buffer.NumElements=UINT(bytes.size()/4);
        srv.Buffer.Flags=D3D12_BUFFER_SRV_FLAG_RAW;
        device_->CreateShaderResourceView(upload.Get(),&srv,cpu);
        cpu.ptr+=increment;
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format=DXGI_FORMAT_R32_TYPELESS;
        uav.ViewDimension=D3D12_UAV_DIMENSION_BUFFER;
        uav.Buffer.NumElements=UINT(outputBytes/4);
        uav.Buffer.Flags=D3D12_BUFFER_UAV_FLAG_RAW;
        device_->CreateUnorderedAccessView(density,nullptr,&uav,cpu);
        if(traceDensityDispatches)
            LOG_INFO("[Density] list={} slot={} pages={} upload={} sweepBytes={} maxNodes={} frozen={} src={:#x} dst={:#x} size={}",
                     static_cast<void*>(list), frameIndex, batch.size(), bytes.size(), sweepBytes, maxNodes, frozen,
                     upload->GetGPUVirtualAddress(),density->GetGPUVirtualAddress(),outputBytes);
        list->SetComputeRootSignature(program_->root.Get());
        list->SetPipelineState(frozen ? program_->frozen.Get() : program_->pipeline.Get());
        ID3D12DescriptorHeap* heaps[]={views.Get()};
        list->SetDescriptorHeaps(1,heaps);
        list->SetComputeRootDescriptorTable(0,gpu);
        gpu.ptr+=increment;
        list->SetComputeRootDescriptorTable(1,gpu);
        const float grid[] = {config_.worldMin.x, config_.worldMin.y, config_.worldMin.z, config_.getVoxelSizeX(),
                              dab.center.x, dab.center.y, dab.center.z, dab.radius, dab.strength};
        list->SetComputeRoot32BitConstants(2, 9, grid, 0);
        const unsigned controls[]{unsigned(dab.flatten),stencil,0,0,
                                  UINT(batch.size()),UINT(bytes.size()),UINT(outputBytes/stride)};
        list->SetComputeRoot32BitConstants(2,7,controls,9);
        static const unsigned width = core::graphicsOption("ISOLITH_DENSITY_BATCH", 0, 0, 64);
        dispatchPages(list, 2, 12, static_cast<unsigned>(batch.size()), (33*33*33 + 127) / 128, width);
        if (smooth) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barrier.UAV.pResource = density;
            vgtrace::barriers(list,1,&barrier);
            list->SetComputeRoot32BitConstant(2,1,11);
            vgtrace::dispatch(list,(33*33*33 + 127) / 128,1,1);
        }
    }
}

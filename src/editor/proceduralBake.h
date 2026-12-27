#pragma once

#include "compute/svo/csgTree.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/terrainAuthoring.h"
#include "compute/svo/voxelizeFootprint.h"
#include "editor/sceneEdits.h"
#include "scene/sceneSerializer.h"

namespace editor {
    // All entity access stays on the scene thread. A job retains the edit
    // provider and both private device samplers until the journal is closed.
    struct ProceduralBake {
        SceneEdits edits;
        compute::svo::VoxelizeFootprint footprint;
        uint64_t terrainGeneration = 0, editGeneration = 0;
        int32_t order = 0;

        std::vector<uint64_t> roots;
        compute::svo::CsgTree tree;
        compute::svo::SvoWorldConfig samplingGrid{};
        bool containsSweep = false;
        std::vector<compute::svo::VoxelizeFootprint> regions;
        uint64_t candidates() const {
            auto count=footprint.totalPages();
            for(const auto& region:regions) count+=region.totalPages();
            return count;
        }

        bool capture(const entt::registry& scene, const std::vector<uint64_t>& selection, std::string& reason) {
            using namespace compute::svo;
            edits = editsOf(scene);
            if (!edits) { reason = "The scene has no editable density journal."; return false; }
            const auto w = core::SceneSerializer::voxelSettingsOf(scene);
            SvoWorldConfig world{w.worldMin,w.worldMax,w.gridX,w.gridY,w.gridZ};
            tree.rebuild(scene,csgContextFromSettings(w));
            auto reject=[&](const char* text) { reason=text; return false; };
            if (!tree.rejected().empty() || selection.empty())
                return reject("Choose valid procedural roots to bake.");
            std::vector<uint64_t> requested;
            for (auto id:selection) {
                auto* node=tree.find(id);
                if (!node || !node->effectiveEnabled || node->isLayer)
                    return reject("Choose enabled procedural objects to bake.");
                auto isRoot=[&](uint64_t root) {
                    return std::find(tree.layerStack().begin(),tree.layerStack().end(),root)!=tree.layerStack().end();
                };
                if (!isRoot(id)) {
                    const auto* parent=tree.find(node->parent);
                    if (!parent || !parent->isProceduralLayer || !isRoot(parent->uuid))
                        return reject("This operand depends on its CSG group. Include the whole group.");
                    id=parent->uuid;
                }
                if (std::find(requested.begin(),requested.end(),id)==requested.end()) requested.push_back(id);
            }
            // A selected expression can move in front of an unselected
            // predecessor only when their influence domains cannot intersect.
            // The fine footprint includes the density and blend support.
            std::vector<VoxelizeFootprint> skipped;
            bool mask=false;
            for (auto root:tree.layerStack()) {
                const auto* node=tree.find(root);
                if (!node || !node->effectiveEnabled || node->isLayer) continue;
                VoxelizeFootprint region;
                const bool valid=computeVoxelizeFootprint(world,SVO_MAX_LODS,tree.influenceBounds(root),region);
                const bool global=node->isProceduralLayer && node->op==core::VoxelBlendMode::Intersect;
                if (std::find(requested.begin(),requested.end(),root)==requested.end()) {
                    mask |= global;
                    if (valid) skipped.push_back(region);
                    continue;
                }
                if (!valid) return reject("A selected root has no valid footprint inside this scene.");
                if (global || mask)
                    return reject("A global intersection would require baking outside this region. Keep it live.");
                for (const auto& earlier:skipped) {
                    const auto& a=earlier.box[0];
                    const auto& b=region.box[0];
                    if (!a.empty && !b.empty &&
                        a.minX<=b.maxX && a.maxX>=b.minX &&
                        a.minY<=b.maxY && a.maxY>=b.minY &&
                        a.minZ<=b.maxZ && a.maxZ>=b.minZ)
                        return reject("Include the overlapping earlier procedural layers to preserve CSG order.");
                }
                if (roots.empty()) footprint=region;
                else regions.push_back(region);
                roots.push_back(root);
            }
            if (roots.size()!=requested.size()) return reject("Select complete procedural roots.");
            tree.selectBakeRoots(roots);
            samplingGrid=world;
            for (auto root:roots)
                for (auto id:tree.subtree(root)) containsSweep |= bool(tree.find(id)->sweep);
            terrainGeneration = edits->terrain().generation();
            editGeneration = edits->generation();
            return true;
        }

        bool run(const compute::svo::TerrainSampler& composed,
                 const compute::svo::TerrainSampler& base, uint64_t layer,
                 compute::svo::TerrainProgress& progress) {
            using namespace compute::svo;
            auto fail = [&](const char* reason) {
                progress.message = progress.cancel ? "Bake cancelled." : reason;
                return false;
            };
            if (!composed || !base || !edits || !footprint.valid || !layer)
                return fail("Private bake sampling is unavailable.");
            auto tx = edits->terrain().begin(terrainGeneration);
            if (!tx || !tx->nextLayerOrder(layer,order))
                return fail("The terrain changed, is busy or cannot accept a new layer.");
            constexpr size_t bytes = VoxelDataProvider::pageBytes;
            std::vector<uint8_t> before(bytes);
            TerrainPage page;
            page.bytes.resize(2*bytes);
            progress.scratchPeak = 3*bytes;
            uint64_t done = 0;
            const auto total = candidates();
            // The renderer samples each cascade at its own pitch. Evaluate both
            // sides at the same lattice site to retain the exact live result,
            // including fractional samples. Never mask an unchanged cell.
            auto box=[&](size_t i,unsigned lod) -> const PageBox& {
                return i ? regions[i-1].box[lod] : footprint.box[lod];
            };
            for (size_t r=0; r<=regions.size(); ++r) for (unsigned lod=0; lod<SVO_MAX_LODS; ++lod) {
                const auto& b = box(r,lod);
                if (b.empty) continue;
                for (auto y=b.minY; y<=b.maxY; ++y)
                    for (auto z=b.minZ; z<=b.maxZ; ++z)
                        for (auto x=b.minX; x<=b.maxX; ++x) {
                            bool covered=false;
                            for(size_t prev=0;prev<r && !covered;++prev)
                                covered=box(prev,lod).contains(x,y,z);
                            if(covered) { ++done; continue; }
                            const VoxelChunkKey k{lod,int(x),int(y),int(z)};
                            // A winding path can leave most of its enclosing
                            // cuboid untouched. Reject identity pages with the
                            // same padded BVH query as the actual dispatch.
                            if (containsSweep && !progress.cancel) {
                                auto query=csgCoarseQueryBounds(samplingGrid,k.x,k.y,k.z,lod);
                                auto program=compileCsgProgram(tree,query,0,true);
                                if (!program.overflowed && program.isBaseOnly) {
                                    progress.fraction=float(++done)/float(total);
                                    continue;
                                }
                            }
                            if (progress.cancel || !base(k,before.data()) || !composed(k,page.bytes.data()))
                                return fail("Cannot sample the complete density stack. Bake discarded.");
                            bool changed = false;
                            for (size_t i=0; i<bytes; ++i) {
                                const bool differs = before[i] != page.bytes[i];
                                page.bytes[bytes+i] = differs ? 255 : 0;
                                changed |= differs;
                            }
                            if (changed) {
                                page.desc = {layer,k,k.y,order,TerrainKind::Voxel,TerrainOp::Masked};
                                if (!tx->put(page)) return fail("Voxel layer limit or journal write failure.");
                                if (lod) ++progress.ancestors;
                                else ++progress.finePages;
                            }
                            progress.fraction = float(++done)/float(total);
                        }
            }
            if (!progress.finePages) return fail("The operation changed no fine density samples.");
            if (progress.cancel || edits->generation()!=editGeneration || !tx->commit(layer))
                return fail("The base changed or the journal could not be committed.");
            return true;
        }
    };
}

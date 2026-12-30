#include "dxcompute/density.h"
#include "support/hybrid_reference.h"
#include "support/profile_reference.h"
#include "dxcompute/authoring.h"
#include "dxcompute/terrainSampler.h"
#include "dxcompute/offlineBake.h"
#include "editor/proceduralBake.h"
#include "geometry/mesh.h"
#include "geometry/terrainExport.h"
#include <iterator>
#include <future>
#include "dxcompute/residency.h"
#include <chrono>
#include <thread>
#include "compute/svo/rockContracts.h"
#include "core/logger.h"
#include "scene/sceneSerializer.h"

#include <d3d12sdklayers.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {
    using Microsoft::WRL::ComPtr;
    using namespace dxcompute;
    using namespace compute::svo;
    namespace fs = std::filesystem;
    constexpr unsigned volume = 33 * 33 * 33;
    constexpr unsigned bytes = 2 * volume * sizeof(uint32_t);

    void check(HRESULT result) {
        if (FAILED(result)) throw std::runtime_error("D3D12 error " + std::to_string(result));
    }

    struct Fixture {
        fs::path directory = fs::temp_directory_path() /
            ("dx12-density-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(GetTickCount64()));
        fs::path scene = directory / "hybrid.scene";

        Fixture() {
            if (!fs::create_directory(directory)) throw std::runtime_error("Failed to create test directory");
            std::ofstream(scene) << R"({
                "format":"dx12engine.scene", "version":1, "name":"Density parity",
                "voxelWorld":{"worldMin":[0,0,0],"worldMax":[64,73,71],"gridX":2,"gridY":2,"gridZ":2},
                "entities":[
                    {"uuid":"1000000000000001","name":"Sphere","voxelNode":{"enabled":true},
                     "transform":{"position":[8,8,8]},"voxelPrimitive":{"kind":0},"voxelSphere":{"radius":5}},
                    {"uuid":"1000000000000002","name":"Layer","voxelLayer":{"source":1}}
                ]})";
            SvoWorldConfig grid{{0,0,0},{64,73,71},2,2,2};
            RawLayerWriter writer(directory / "hybrid.layers/1000000000000002.voxel",
                                  grid, 0x1000000000000002ull, "Layer");
            std::array<uint8_t, SVO_PAGE_BYTES> raw{};
            raw[1 + 3*32 + 2*1024] = 164;
            raw[13 + 8*32 + 8*1024] = 189;
            writer.add({0,0,0,0,0,0}, raw.data());
            for (int h = 1; h != 8; ++h) {
                raw.fill(static_cast<uint8_t>(190+h));
                writer.add({h&1,h>>2,(h>>1)&1,0,0,0}, raw.data());
            }
            for (unsigned lod = 1; lod < SVO_MAX_LODS; ++lod) {
                raw.fill(static_cast<uint8_t>(41 + lod));
                writer.add({0,0,0,lod,0,0}, raw.data());
            }
            writer.finish();

            RawLayer layer(directory / "hybrid.layers/1000000000000002.voxel", grid,
                           0x1000000000000002ull);
            if (!layer.preflight() || !layer.occupied({0,0,0,0,0,0}))
                throw std::runtime_error("Missed finer surface");
            for (unsigned lod = 1; lod < SVO_MAX_LODS; ++lod) {
                const Page p{0,0,0,lod,0,0};
                RawLayer::Snapshot stored;
                if (layer.readBlocking(p,0,stored) != VoxelRead::Ready || (*stored)[0] != 41 + lod || layer.occupied(p))
                    throw std::runtime_error("RAW cascade indexing or occupancy mismatch");
            }
        }

        ~Fixture() {
            std::error_code ignored;
            fs::remove_all(directory, ignored);
        }
    };

    ComPtr<ID3D12Resource> buffer(ID3D12Device* device, bool readback) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = readback ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (!readback) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> resource;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
              readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
              nullptr, IID_PPV_ARGS(&resource)));
        return resource;
    }

    void validateSceneReset() {
        Residency ledger;
        VirtualGeometryFrame frame;
        const auto key = makePageKey(0,0,0,0);
        const std::vector<NeededChunk> needed{{key, 0.f, true}};
        for (unsigned pass = 0; pass < 4; ++pass) {
            ledger.plan(frame, needed, 1);
            if (frame.batch().size() != 1 || frame.batch()[0].slot != 0 ||
                frame.batch()[0].evicts() || !ledger.refreshes().empty())
                throw std::runtime_error("Old density allocation survived a scene reset");
            ledger.apply(frame.batch(), pass + 1);
            ledger.stage(key, 1, true, true);
            ledger.flip();
            ledger.markVisible(key, pass + 1);
            ledger.dirtyIfChanged(key, 2);
            ledger.plan(frame, needed, 1);
            if (!ledger.drawable(key) || ledger.refreshes().size() != 1)
                throw std::runtime_error("Missing live density refresh");
            ledger.invalidate({}, {}, true);
            ledger.invalidate({}, {}, true); // provider and pool can both change on one open
            const auto& counters = ledger.counters(0);
            if (ledger.drawable(key) || ledger.isResident(key) || !ledger.pages().empty() ||
                !ledger.refreshes().empty() || counters.fills != pass + 1 || counters.evictions != counters.fills)
                throw std::runtime_error("Stale density metadata after scene reset");
        }
    }

    void validateSculptBake(ID3D12Device* device,const fs::path& directory) {
        entt::registry scene;
        core::GlobalVoxelSettings w;
        w.worldMin={0,0,0};
        w.worldMax={32,32,32};
        w.gridX=w.gridY=w.gridZ=1;
        core::SceneSerializer::setVoxelSettings(scene,w);
        auto data=std::make_shared<VoxelDataProvider>();
        if(!data->open(directory/"sculpt") || !editor::bindEditGrid(data,w))
            throw std::runtime_error("Cannot initialize sculpt journal");
        scene.ctx().emplace<editor::SceneEdits>(data);
        auto queue=makeSamplerQueue();
        auto node=[&](uint64_t id,DirectX::XMFLOAT3 center) {
            auto entity=scene.create();
            scene.emplace<core::UUIDComponent>(entity,core::UUIDComponent{id});
            scene.emplace<core::VoxelNodeComponent>(entity);
            auto& pose=scene.emplace<core::transform>(entity);
            pose.position=center;
            pose.currentMatrix=pose.getMatrix();
            return entity;
        };
        auto layer=[&](uint64_t id,core::VoxelBlendMode op) {
            auto& row=scene.emplace<core::ProceduralLayerComponent>(node(id+1,{}));
            row.content=id;
            row.layerOrder=int(id);
            row.blendMode=op;
        };
        auto mesh=std::make_shared<geometry::Mesh>();
        mesh->positions={{0,0,0},{14,0,0},{0,14,0},{0,0,14}};
        mesh->indices={0,2,1,0,1,3,1,2,3,0,3,2};
        geometry::MeshReport report;
        geometry::MeshOptions options;
        options.solid=true;
        if(!geometry::prepareMesh(*mesh,options,report)) throw std::runtime_error(report.error);
        auto solid=node(10,{4.25f,4.25f,4.25f});
        scene.emplace<core::VoxelPrimitiveComponent>(solid).kind=core::VoxelPrimitiveKind::Mesh;
        scene.emplace<core::VoxelMeshComponent>(solid).mesh=mesh;
        layer(10,core::VoxelBlendMode::Union);
        for(uint64_t id:{20,30}) {
            float center=id==20 ? 27.f : 8.f;
            auto sphere=node(id,{center,center,center});
            scene.emplace<core::VoxelPrimitiveComponent>(sphere).kind=core::VoxelPrimitiveKind::Sphere;
            scene.emplace<core::VoxelSphereComponent>(sphere).radius=id==20 ? 2.f : 2.5f;
            layer(id,id==20 ? core::VoxelBlendMode::Union : core::VoxelBlendMode::Subtract);
        }

        // Exercise the same immutable field, OBJ extraction, staged DX12
        // density and journal paths as the editor, including an interior cut.
        auto extract=[&](const char* name) {
            auto sample=captureSampler(queue,device,scene,data.get());
            std::vector<uint8_t> density(VoxelDataProvider::pageBytes);
            if(!sample({0,0,0,0},density.data())) throw std::runtime_error("Sculpt probe failed");
            const auto path=directory/name;
            const auto result=geometry::exportTerrainObj(path,{w.worldMin,w.worldMax,1,1,1},sample,{});
            if(!result.ok || !result.triangles) throw std::runtime_error("Sculpt OBJ failed "+result.error);
            std::ifstream input(path,std::ios::binary);
            std::string obj{std::istreambuf_iterator<char>(input),std::istreambuf_iterator<char>()};
            if(obj.empty()) throw std::runtime_error("Missing sculpt OBJ");
            return std::make_pair(std::move(density),std::move(obj));
        };
        const auto live=extract("live.obj");
        auto value=[&](int c) { return live.first[c+32*c+1024*c]; };
        if(value(6)<128 || value(8)>=128 || value(27)<128)
            throw std::runtime_error("Missing Mesh Solid, cutter or sphere");
        auto& store=data->terrain();
        auto bake=[&](std::vector<uint64_t> ids,uint64_t target,bool mustReject=false) {
            editor::ProceduralBake plan;
            std::string reason;
            if(!plan.capture(scene,ids,reason)) throw std::runtime_error(reason);
            auto composed=captureSampler(queue,device,scene,data.get(),true,true,&plan.tree);
            auto base=captureSampler(queue,device,scene,data.get(),true,false);
            unsigned rejectedLod=0;
            if(!plan.remaining.layerStack().empty()) {
                auto check=captureBakeCheck(queue,device,scene,data.get(),plan.remaining);
                plan.verify=[check,&rejectedLod](VoxelChunkKey key,const uint8_t* samples) {
                    if(check(key,samples)) return true;
                    rejectedLod=key.lod;
                    return false;
                };
            }
            TerrainProgress progress;
            const auto prior=store.generation();
            const auto committed=plan.run(composed,base,target,progress);
            if(mustReject) {
                if(committed || !rejectedLod || store.generation()!=prior || !store.layerList().empty())
                    throw std::runtime_error("Unsafe split was not withdrawn at a filtered level");
                std::printf("DX12 overlapping cutter split rejected at L%u, journal unchanged\n",rejectedLod);
                return;
            }
            if(!committed) throw std::runtime_error(progress.message);
            for(auto root:plan.roots) for(auto member:plan.tree.subtree(root))
                scene.destroy(plan.tree.find(member)->entity);
        };
        // The live coarse path filters after subtraction. Moving an
        // overlapping cutter after the filter alters the density and must
        // roll back even when every L0 sample is unchanged.
        bake({10,20},2,true);
        if(extract("rejected.obj")!=live) throw std::runtime_error("Rejected bake changed density or OBJ");
        // The later sphere is disjoint from the earlier mesh in this same
        // 32-cubed page. Move it first, then bake the interacting pair.
        bake({20},2);
        if(extract("partial.obj")!=live) throw std::runtime_error("Partial bake changed density or OBJ");
        bake({10,30},3);
        if(extract("baked.obj")!=live) throw std::runtime_error("Bake changed density or OBJ");
        auto tx=store.begin();
        std::atomic<bool> cancel{false};
        if(!tx || !tx->mergeVoxelLayers({3,2},cancel) || !tx->commit(42))
            throw std::runtime_error("Failed to merge sculpt layers");
        tx.reset();
        if(extract("merged.obj")!=live || !store.undo(42) || extract("undo.obj")!=live ||
           !store.redo(42) || extract("redo.obj")!=live)
            throw std::runtime_error("Merge or history changed density or OBJ");
        std::printf("DX12 Mesh Solid, sphere and cutter exact through bake, merge and history "
                    "(%zu samples, %zu OBJ bytes)\n",live.first.size(),live.second.size());
    }

    void validate(ID3D12Device* device, bool hybridOnly) {
        validateSceneReset();
        Fixture fixture;
        Density density;
        density.initialize(device, fixture.scene);
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> list;
        ComPtr<ID3D12Fence> fence;
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)));
        check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)));
        check(device->CreateCommandList(0, desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
        auto pool = buffer(device, false);
        auto result = buffer(device, true);
        UINT64 signal = 0;
        std::vector<uint32_t> samples(2 * volume);
        auto readPages = [&](Density& source, const std::vector<Page>& pages) {
            if (signal) {
                check(allocator->Reset());
                check(list->Reset(allocator.Get(), nullptr));
            }
            uint64_t revision;
            for (auto p : pages) if (!source.stage(p,revision,true,true)) throw std::runtime_error("Read preflight");
            source.record(list.Get(), pages, 0, pool.Get());
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {pool.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_COPY_SOURCE};
            list->ResourceBarrier(1, &barrier);
            list->CopyResource(result.Get(), pool.Get());
            std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
            list->ResourceBarrier(1, &barrier);
            check(list->Close());
            ID3D12CommandList* commands[] = {list.Get()};
            queue->ExecuteCommandLists(1, commands);
            check(queue->Signal(fence.Get(), ++signal));
            check(fence->SetEventOnCompletion(signal, nullptr));
            check(device->GetDeviceRemovedReason());
            void* mapped;
            check(result->Map(0, nullptr, &mapped));
            std::memcpy(samples.data(), mapped, bytes);
            result->Unmap(0, nullptr);
        };
        {
            namespace ref = hybrid_reference;
            entt::registry scene;
            core::GlobalVoxelSettings w;
            w.worldMin = {-128,-32,-128};
            w.worldMax = {128,96,128};
            w.gridX = w.gridZ = 8;
            w.gridY = 4;
            core::SceneSerializer::setVoxelSettings(scene,w);
            VoxelDataProvider data;
            ref::seed(data,fixture.directory/"subtraction");
            Density live;
            live.initialize(device,scene);
            live.setProvider(&data);
            auto sampling = makeSamplerQueue();
            std::vector<dxcompute::TerrainSampler> snapshots;
            for (auto stage : ref::stages) {
                ref::configure(scene,stage);
                const auto dirty = live.refresh(scene);
                if (stage != ref::Before && dirty.isEmpty())
                    throw std::runtime_error("Missed live edit invalidation");
                auto sampler = captureSampler(sampling,device,scene,&data);
                snapshots.push_back(sampler);
                CsgTree model;
                model.rebuild(scene,csgContextFromSettings(w));
                auto contact = captureHaloSampler(sampling,device,scene,&data,&model);
                model.selectBakeRoots({});
                auto verifyBake = captureBakeCheck(sampling,device,scene,&data,model);
                model = CsgTree{}; // verify the worker does not borrow the editor model
                for (int row : ref::rows) {
                    const std::vector<Page> pair{{4,1,row,0,0,1},{5,1,row,0,1,1}};
                    if (stage == ref::Sphere && !live.occupied(pair.front()))
                        throw std::runtime_error("Live cavity lost during classification");
                    readPages(live,pair);
                    std::array<uint8_t,volume> halo;
                    if (!contact || !contact({0,4,1,row},halo))
                        throw std::runtime_error("Procedural contact capture failed");
                    for (size_t j=0;j<halo.size();++j)
                        if (halo[j]!=samples[j]) throw std::runtime_error("Contact halo differs from density");
                    for (int i=0;i<2;++i) {
                        // Include positive face of left page, then owner.
                        ref::verify("DX12",stage,row,4+i,i==0 ? 33 : 32,[&](int x,int y,int z) {
                            return samples[i*volume + x + 33*z + 1089*y];
                        });
                        std::array<uint8_t,ref::pageBytes> queried;
                        if (!sampler({0,4+i,1,row},queried.data()))
                            throw std::runtime_error("Hybrid sampler failure");
                        if (!verifyBake || !verifyBake({0,4+i,1,row},queried.data()))
                            throw std::runtime_error("Tentative bake changed final density");
                        ref::verify("DX12 private",stage,row,4+i,32,[&](int x,int y,int z) {
                            return queried[x+32*z+1024*y];
                        });
                    }
                }
                std::printf("Hybrid DX12 %s: 266240 render and 262144 private samples exact "
                            "(height, solid, masked voxel, edit)\n",ref::names[stage]);
            }
            // Keep old revisions alive past scene restoration. Two contact
            // workers may sample different revisions on the same queue.
            sampling.reset();
            auto query = [&](ref::Stage stage) {
                for (int row : ref::rows) {
                    std::array<uint8_t,ref::pageBytes> page;
                    if (!snapshots.at(stage)({0,4,1,row},page.data()))
                        throw std::runtime_error("Retained DX12 sampler failed");
                    ref::verify("DX12 retained",stage,row,4,32,[&](int x,int y,int z) {
                        return page[x+32*z+1024*y];
                    });
                }
            };
            auto previous = std::async(std::launch::async,query,ref::TunnelOnly);
            query(ref::Restored);
            previous.get();
            std::puts("Concurrent DX12 sampler snapshots passed");
        }
        {
            entt::registry scene;
            core::GlobalVoxelSettings w;
            w.worldMin = {-128,-32,-128};
            w.worldMax = {128,96,128};
            w.gridX = w.gridZ = 8;
            w.gridY = 4;
            core::SceneSerializer::setVoxelSettings(scene,w);
            Density live;
            live.initialize(device,scene);
            for (auto profile : profile_reference::profiles) {
                profile_reference::configure(scene,profile);
                if (live.refresh(scene).isEmpty()) throw std::runtime_error("Missed profile change");
                readPages(live, {{4,1,4,0,0,1},{5,1,4,0,1,1}});
                profile_reference::verify("DX12",profile,[&](int page,int x,int y,int z) {
                    return samples[page*volume + x + 33*z + 1089*y];
                });
            }
            std::puts("DX12 cone, inverted cone, frustum and torus union and subtraction probes passed");
        }
        validateSculptBake(device,fixture.directory);
        if (hybridOnly) return;
        readPages(density, {{0,0,0,0,1,1}, {0,0,0,1,0,0}});
        auto expect = [&](unsigned slot, int x, int y, int z, unsigned expected) {
            unsigned actual = samples[slot*volume + x + z*33 + y*33*33];
            if (actual != expected) {
                std::fprintf(stderr, "slot %u (%d,%d,%d): %u expected %u\n", slot,x,y,z,actual,expected);
                throw std::runtime_error("Unexpected GPU density");
            }
        };
        const auto scale = affineLipschitz(Affine3x4{});
        expect(1,8,8,8,255);
        expect(1,8,13,8,kDensityIsovalue);
        expect(1,8,8,14,densityFromDistance(scale,2));
        expect(1,13,8,8,189);
        expect(1,1,2,3,164);
        expect(0,16,16,16,42);
        expect(0,4,4,4,densityFromDistance(-4*scale,4));
        for (int h = 1; h != 8; ++h)
            expect(1, (h&1)?32:0, (h&4)?32:0, (h&2)?32:0, 190+h);
        std::puts("DX12 hybrid density: 14/14 samples passed (CSG, RAW, both LODs, all seven halo regions)");
        {
            VoxelDataProvider data;
            entt::registry scene;
            if (!core::SceneSerializer::loadFromFile(scene,fixture.scene.string()) ||
                !Density::loadLayers(scene,fixture.directory/"hybrid.layers") ||
                !data.open(fixture.directory/"contact") || !data.bindGrid({2,2,2,0,0,0,1}))
                throw std::runtime_error("Contact journal");
            auto halo=captureHaloSampler(makeSamplerQueue(),device,scene,&data);
            std::array<uint8_t,volume> page;
            for (unsigned lod=0;lod<2;++lod) {
                if (!halo || !halo({lod,0,0,0},page)) throw std::runtime_error("Contact sample failed");
                for (unsigned i=0;i<volume;++i)
                    if (page[i]!=samples[(1-lod)*volume+i])
                        throw std::runtime_error("Frozen contact page disagrees with DX12 density");
            }
        }

        {
            entt::registry blank;
            core::GlobalVoxelSettings w;
            w.worldMin = {-31,-11,-19};
            w.worldMax = {33,80,54};
            w.gridX = w.gridY = w.gridZ = 2;
            core::SceneSerializer::setVoxelSettings(blank,w);
            const VoxelEditGrid grid{2,2,2,-31,-11,-19,1};
            VoxelDataProvider store;
            const auto directory = fixture.directory / "atlas";
            if (!store.open(directory) || !store.bindGrid(grid))
                throw std::runtime_error("Terrain test journal");
            auto tx = store.terrain().begin();
            if (!tx) throw std::runtime_error("Terrain test transaction");
            for (int z=0;z<2;++z) for (int x=0;x<2;++x) {
                TerrainPage tile;
                const float h = 20.25f + x + 2*z;
                tile.desc = {1,{0,x,0,z},1,0,TerrainKind::Height,TerrainOp::Union,-9,h,h};
                std::array<float,1024> row;
                row.fill(h);
                row[9+32*10] = TerrainHole;
                tile.bytes.resize(sizeof(row));
                std::memcpy(tile.bytes.data(),row.data(),sizeof(row));
                if (!tx->put(tile)) throw std::runtime_error("Terrain tile write");
            }
            TerrainPage tunnel;
            tunnel.desc = {2,{0,0,0,0},0,1,TerrainKind::Voxel,TerrainOp::Subtract};
            tunnel.bytes.resize(65536);
            tunnel.bytes[5+7*32+6*1024] = tunnel.bytes[32768+5+7*32+6*1024] = 255;
            if (!tx->put(tunnel) || !tx->commit()) throw std::runtime_error("Terrain tunnel commit");
            tx.reset();
            if (!store.close() || !store.open(directory) || !store.bindGrid(grid))
                throw std::runtime_error("Cold terrain restart");
            Density atlas;
            atlas.initialize(device,blank);
            atlas.setProvider(&store);
            Page first{0,0,0,0,0,1};
            if (!atlas.occupied(first) || !atlas.revision(first) || atlas.uploadBytes())
                throw std::runtime_error("Terrain publication or premature GPU allocation");
            readPages(atlas,{first,{1,0,0,0,1,1}});
            if (atlas.terrainStagedBytes() || !atlas.uploadBytes())
                throw std::runtime_error("Terrain upload lifetime");
            auto sampler = captureSampler(device,blank,&store);
            std::array<uint8_t,32768> queried;
            if (!sampler({0,0,0,0},queried.data())) throw std::runtime_error("Terrain query");
            for (int y=0;y<33;++y) for (int z=0;z<33;++z) for (int x=0;x<33;++x) {
                // Independent analytic plane, positive owners and one masked cutter.
                const double h = 20.25 + (x==32) + 2*(z==32);
                const bool air = y<2 || (x==9 && z==10) || (x==5 && y==6 && z==7);
                const unsigned expectedByte = air ? 0u :
                    unsigned(std::clamp(127.5 + (h-(y-11))*63.5, 0.0, 255.0));
                expect(0,x,y,z,expectedByte);
                if (x==32) expect(1,0,y,z,expectedByte);
                if (x<32 && y<32 && z<32 && queried[x+32*z+1024*y] != expectedByte)
                    throw std::runtime_error("Private terrain sampler disagreement");
            }
            std::printf("DX12 cold virtual terrain: 35937 samples, 1089 shared face, "
                        "32768 private samples, %llu upload bytes\n",atlas.uploadBytes());
        }

        // A private queue edits both sides of the positive X seam. No
        // rendering queue resource is supplied to the authoring instance.
        VoxelDataProvider edits;
        if (!edits.open(fixture.directory / "work", 16, 24)) throw std::runtime_error("No journal");
        std::array<uint8_t, SVO_PAGE_BYTES> expected{};
        {
            Authoring brush;
            brush.initialize(device, edits, fixture.scene);
            for (int i = 0; i < 2; ++i)
                if (!brush.enqueue({{32,8,8},3.f,i ? -0.25f : 0.5f})) throw std::runtime_error("Dab rejected");
            brush.update();
            readPages(density, {{0,0,0,0,0,1}});
            expect(0,32,8,8,191); // previous renderer snapshot
            if (!brush.flush() || brush.stats().commits != 4 || brush.stats().hits != 2)
                throw std::runtime_error("Overlapping edit transactions");
            brush.enqueue({{32,8,8},3.f,1.f});
            brush.update();
            brush.cancel();
            if (!brush.flush() || edits.generation() != 4) throw std::runtime_error("Cancel");
            if (!edits.saveTo(fixture.directory / "saved") || !edits.close())
                throw std::runtime_error("Snapshot");
            auto stats = brush.stats();
            std::printf("DX12 brush GPU %llu B, staging %llu B, %llu B readback, %llu commits, %llu hits\n",
                        stats.gpuBytes, stats.stagingBytes, stats.transfers, stats.commits, stats.hits);
        }
        if (!edits.open(fixture.directory / "saved", 16, 24)) throw std::runtime_error("Reload");
        density.setProvider(&edits);
        for (unsigned lod = 0; lod < SVO_MAX_LODS; ++lod) {
            Page p{0,0,0,lod,0,1};
            if (edits.readBlocking({lod,0,0,0}, expected.data()) != VoxelRead::Ready)
                throw std::runtime_error("Lost parent");
            if (!lod) {
                std::array<uint8_t,SVO_PAGE_BYTES> rightData{};
                if (edits.readBlocking({0,1,0,0}, rightData.data()) != VoxelRead::Ready ||
                    rightData[8*32+8*1024] != 167) throw std::runtime_error("Lost repeated seam edits");
            }
            uint64_t revision;
            if (!density.stage(p, revision) || !revision) throw std::runtime_error("Missing latest version");
            // Verify every journal byte before the live procedural stack.
            density.setIncludeProcedural(false);
            readPages(density, {p});
            if (!lod) expect(0,32,8,8,167);
            for (unsigned y = 0; y < 32; ++y)
                for (unsigned z = 0; z < 32; ++z)
                    for (unsigned x = 0; x < 32; ++x)
                        expect(0,x,y,z,expected[x+32*z+1024*y]);
            // Then verify the final composition independently. The sphere
            // remains live above the journal. Coarse pages integrate the
            // bounded field at four tetrahedral sample positions.
            density.setIncludeProcedural(true);
            readPages(density, {p});
            const float step = float(1u << lod);
            const float band = 2.f*step;
            for (int y=0;y<32;++y) for (int z=0;z<32;++z) for (int x=0;x<32;++x) {
                const unsigned base = expected[x+32*z+1024*y];
                const float offset = lod ? step / std::sqrt(12.f) : 0.f;
                float sum = 0;
                for (int i=0;i<4;++i) {
                    const int u = (i&1) ? 1 : -1;
                    const int v = (i&2) ? 1 : -1;
                    const float dx=x*step-8+u*offset, dy=y*step-8+v*offset, dz=z*step-8+u*v*offset;
                    // The live leaf's influence box is fixed at base pitch
                    // (radius 5 plus the two-metre band), even at coarse LOD.
                    if ((std::max)({std::abs(dx),std::abs(dy),std::abs(dz)}) > 7.f) {
                        sum += base;
                        continue;
                    }
                    const float distance = (std::sqrt(dx*dx+dy*dy+dz*dz)-5.f)*scale;
                    sum += std::clamp((std::max)(float(base),127.f-distance*127.f/band),0.f,255.f);
                }
                expect(0,x,y,z,unsigned(sum*.25f+.5f));
            }
        }
        std::puts("DX12 return to edited region: 360448 journal and 360448 composed samples exact");
        density.setProvider(nullptr);

        // Exceed the private GPU LRU, RAM and queue while walking an
        // otherwise empty world. A returning stroke must fault the first
        // edited page from disk, even when the render cache has never seen it.
        {
            entt::registry blank;
            core::GlobalVoxelSettings w;
            w.worldMin = {0,0,0};
            w.worldMax = {131072,32,32};
            w.gridX = 4096;
            w.gridY = w.gridZ = 1;
            core::SceneSerializer::setVoxelSettings(blank, w);
            VoxelDataProvider churn;
            if (!churn.open(fixture.directory / "pressure", 12, 11)) throw std::runtime_error("Pressure open");
            Authoring brush;
            brush.initialize(device, churn, blank);
            // The camera is in the other half of the grid, even at LOD10.
            // Compare actual ledger operations while private GPU jobs and
            // writes are in flight. No timing assumption enters the oracle.
            constexpr unsigned count = Residency::Slots + 1;
            Residency control, edited;
            VirtualGeometryFrame a, b;
            density.setProvider(&churn);
            auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(3);
            uint64_t times[2]{};
            for (unsigned i = 0; i < count; ++i) {
                while (!brush.enqueue({{16.f + i*32,16,16},4.f,0.5f})) {
                    brush.update();
                    if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("Pressure timeout");
                    std::this_thread::yield();
                }
                brush.update();
                auto key = makePageKey(3072 + (i*19) % 512,0,0,0);
                std::vector<NeededChunk> needed{{key, 0.f, true}};
                expandNeededAncestors(needed, SVO_MAX_LODS);
                auto replay = [&](Residency& ledger, VirtualGeometryFrame& plan, unsigned run) {
                    auto start = std::chrono::steady_clock::now();
                    if (run) for (auto& [k,r] : ledger.pages())
                        ledger.dirtyIfChanged(k, density.revision({pageKeyX(k),pageKeyY(k),pageKeyZ(k),
                                                                pageKeyLod(k),r.slot,0}));
                    ledger.plan(plan, needed, 24);
                    ledger.apply(plan.batch(), i+1);
                    ledger.flip();
                    ledger.markVisible(key, i+1);
                    times[run] += std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now()-start).count();
                };
                replay(control,a,0);
                replay(edited,b,1);
                if (control.pages().size() != edited.pages().size() || !edited.refreshes().empty())
                    throw std::runtime_error("Offscreen edits changed residency");
                for (auto& [k,ref] : control.pages()) {
                    auto& actual = edited.pages().at(k);
                    if (actual.slot != ref.slot || actual.lastVisible != ref.lastVisible)
                        throw std::runtime_error("Offscreen edits changed page history");
                }
            }
            uint64_t fills = 0, evictions = 0, requests = 0, temperatures = 0;
            for (unsigned l = 0; l < SVO_MAX_LODS; ++l) {
                auto x = control.counters(l), y = edited.counters(l);
                if (x.fills != y.fills || x.requests != y.requests || x.evictions != y.evictions ||
                    x.temperatureUpdates != y.temperatureUpdates) throw std::runtime_error("Ledger mismatch");
                fills += x.fills;
                evictions += x.evictions;
                requests += x.requests;
                temperatures += x.temperatureUpdates;
            }
            density.setProvider(nullptr);
            std::printf("DX12 paired %u frames: %llu requests, %llu fills, %llu evictions, %llu temperatures, "
                        "mean planning %.2f / %.2f us\n", count, requests, fills, evictions, temperatures,
                        times[0]/(1000.*count), times[1]/(1000.*count));
            if (!brush.flush() || !brush.stats().evictions || !churn.stats().evictions)
                throw std::runtime_error("Expected GPU and RAM churn");
            if (!brush.enqueue({{16,16,16},4.f,0.5f}) || !brush.flush() ||
                churn.readBlocking({0,0,0,0}, expected.data()) != VoxelRead::Ready ||
                expected[16+16*32+16*1024] != 192 || !churn.stats().readBytes)
                throw std::runtime_error("Missing latest edited density after tier migration");
            std::printf("DX12 pressure %llu commits, %llu GPU evictions, %llu RAM evictions, %llu bytes read "
                        "from disk, %llu written in %llu us, peak queue %zu\n",
                        brush.stats().commits, brush.stats().evictions, churn.stats().evictions, churn.stats().readBytes,
                        churn.stats().writtenBytes, churn.stats().writeMicros, churn.stats().peakQueueDepth);
            if (brush.stats().commits != count + 1 || churn.stats().peakQueueDepth > 11)
                throw std::runtime_error("Pressure accounting");
        }

        {
            entt::registry blank;
            core::GlobalVoxelSettings w;
            w.worldMin = {0,0,0};
            w.worldMax = {64,32,32};
            w.gridX = 2;
            w.gridY = w.gridZ = 1;
            core::SceneSerializer::setVoxelSettings(blank,w);
            VoxelDataProvider data;
            if (!data.open(fixture.directory / "smooth")) throw std::runtime_error("Smooth open");
            constexpr unsigned row = 16*1024+16*32;
            expected.fill(0);
            expected[row+31] = 200;
            if (!data.commit({0,0,0,0},expected.data())) throw std::runtime_error("Seed");
            Authoring brush;
            brush.initialize(device,data,blank);
            DensityDab dab{{31.5f,16,16},1,1};
            dab.smooth = true;
            if (!brush.enqueue(dab) || !brush.flush() ||
                data.readBlocking({0,0,0,0},expected.data()) != VoxelRead::Ready ||
                expected[row+31] != 50 ||
                data.readBlocking({0,1,0,0},expected.data()) != VoxelRead::Ready ||
                expected[row] != 25)
                throw std::runtime_error("Smooth did not use both original faces");
            dab.smooth = false;
            dab.flatten = true;
            if (!brush.enqueue(dab) || !brush.flush() ||
                data.readBlocking({0,1,0,0},expected.data()) != VoxelRead::Ready ||
                expected[row] != 127) throw std::runtime_error("Plane mismatch");
            std::puts("DX12 smooth across seam 50/25 and horizontal flatten 127 passed");
        }

        // Start empty, then edit the exact ECS types consumed by the editor.
        entt::registry scene;
        core::GlobalVoxelSettings settings;
        settings.worldMin = {0,0,0};
        settings.worldMax = {128,39,48};
        settings.gridX = 4;
        settings.gridY = settings.gridZ = 1;
        core::SceneSerializer::setVoxelSettings(scene, settings);
        Density live;
        live.initialize(device, scene);
        const auto mesh = scene.create();
        scene.emplace<core::UUIDComponent>(mesh, core::UUIDComponent{100});
        scene.emplace<core::MeshAssetComponent>(mesh).meshUri = "file://assets/DamagedHelmet.gltf";
        scene.emplace<core::transform>(mesh).position = {2,3,4};
        if (!Density::unsupportedReason(scene).empty() || !live.refresh(scene).isEmpty())
            throw std::runtime_error("Mesh placement invalidated or rejected terrain");
        scene.get<core::transform>(mesh).position.y += 1;
        if (!live.refresh(scene).isEmpty()) throw std::runtime_error("Mesh transform dirtied terrain");
        std::puts("DX12 mesh coexistence passed");
        for (auto budget : {768u, 1024u, 768u, 1024u}) {
            settings.meshCacheBudgetMB = budget;
            core::SceneSerializer::setVoxelSettings(scene, settings);
            if (!live.refresh(scene).isEmpty() || live.settings().meshCacheBudgetMB != budget)
                throw std::runtime_error("Budget-only change did not reach geometry");
        }
        settings.streamingEnabled = false;
        settings.streamingRadius = 96;
        settings.streamingEvictMargin = 48;
        core::SceneSerializer::setVoxelSettings(scene, settings);
        if (!live.refresh(scene).isEmpty() || live.settings().streamingEnabled ||
            live.settings().streamingRadius != 96 || live.settings().streamingEvictMargin != 48)
            throw std::runtime_error("Stale streaming settings after refresh");
        auto rejected = settings;
        rejected.meshCacheBudgetMB = 768;
        rejected.gridX = 0;
        core::SceneSerializer::setVoxelSettings(scene, rejected);
        if (!live.refresh(scene).isEmpty() || live.settings().meshCacheBudgetMB != settings.meshCacheBudgetMB)
            throw std::runtime_error("Rejected scene replaced accepted budget");
        core::SceneSerializer::setVoxelSettings(scene, settings);
        std::puts("DX12 scene reset, slot accounting and settings-only transitions passed");
        auto node = [&](uint64_t id) {
            auto e = scene.create();
            scene.emplace<core::UUIDComponent>(e, core::UUIDComponent{id});
            scene.emplace<core::VoxelNodeComponent>(e);
            return e;
        };
        auto sphere = [&](uint64_t id, float x) {
            auto e = node(id);
            scene.emplace<core::transform>(e).position = {x,16,16};
            scene.emplace<core::VoxelPrimitiveComponent>(e);
            scene.emplace<core::VoxelSphereComponent>(e).radius = 6;
            return e;
        };
        const auto first = sphere(1,28);
        const auto right = sphere(2,36);
        auto& join = scene.emplace<core::VoxelOperatorComponent>(node(3));
        join.operandA = 1;
        join.operandB = 2;
        join.blendRadius = 4;
        const std::vector<Page> pair{{0,0,0,0,0,0}, {1,0,0,0,1,0}};

        // Both spheres reach exactly two metres into the common face.
        const float reach = 2 * scale;
        const float h = 1 - reach / 2;
        const float distances[] = {-reach, reach, -reach, -reach - 1, reach + h*h};
        for (unsigned mode = 0; mode != 5; ++mode) {
            join.op = static_cast<core::VoxelBlendMode>(mode);
            if (live.refresh(scene).isEmpty() || !live.refresh(scene).isEmpty())
                throw std::runtime_error("Missed edit or invalidation on an idle frame");
            readPages(live, pair);
            expect(0,32,16,16,densityFromDistance(distances[mode],2));
            // x=24 lies exactly on B's expanded smooth influence bound.
            // A is -2*scale and -B is -6*scale; smooth max adds h²*k/4.
            const float left = mode == 4 ? -reach + h*h : -reach;
            expect(0,24,16,16,mode == 2 ? 0 : densityFromDistance(left,2));
            for (int y = 0; y != 33; ++y)
                for (int z = 0; z != 33; ++z)
                    expect(1,0,y,z,samples[32 + z*33 + y*33*33]);
        }

        join.op = core::VoxelBlendMode::Union;
        scene.get<core::transform>(right).position.x = 110;
        const auto dirty = live.refresh(scene);
        if (dirty.min.x > 36 || dirty.max.x < 110 || live.occupied({2,0,0,0,0,0}) ||
            !live.occupied({3,0,0,0,0,0}) || !live.occupied({1,0,0,1,0,0}))
            throw std::runtime_error("Incorrect CSG dirty region or sparse cascade occupancy");
        readPages(live, {{1,0,0,0,0,0}, {3,0,0,0,1,0}});
        // The cutter has moved away. x=36 is now the positive two-metre
        // band edge of A, outside the surface but still sampled by the SDF.
        expect(0,4,16,16,densityFromDistance(reach,2));
        expect(0,5,16,16,0);
        expect(1,14,16,16,255);
        readPages(live, {{0,0,0,1,0,0}, {1,0,0,1,1,0}});
        // LOD1 quadrature points are a metre from the centre. A single
        // point sample would return the distance at -6, never -5.
        expect(0,14,8,8,densityFromDistance(-5*scale,4));
        expect(1,23,8,8,densityFromDistance(-5*scale,4));

        // The only remaining leaf's influence starts at x=64.25, strictly
        // outside the first group. Two of its x=64 filter taps still reach it.
        scene.get<core::VoxelNodeComponent>(first).enabled = false;
        scene.get<core::transform>(right).position.x = 72.25f;
        live.refresh(scene);
        if (!live.occupied({0,0,0,1,0,0}))
            throw std::runtime_error("Culled a coarse page reached by a filter tap");
        readPages(live, {{0,0,0,1,0,0}, {1,0,0,1,1,0}});
        const auto filteredFace = samples[32 + 8*33 + 8*33*33];
        if (filteredFace == 0) throw std::runtime_error("Expected a non-empty filtered halo");
        expect(1,0,8,8,filteredFace);
        scene.clear();
        if (live.refresh(scene).isEmpty() || !live.bounds().isEmpty())
            throw std::runtime_error("Deleting the final live source left stale density");
        // Compare an isolated compressed bake with simultaneous render evaluation
        // of the same input. A second compressed source cuts into the shared edge.
        auto subject = sphere(10,32);
        auto root = node(11);
        scene.emplace<core::ProceduralLayerComponent>(root).content = 10;
        live.refresh(scene);
        BakeInput input;
        if (!input.capture(scene,11)) throw std::runtime_error("Offline capture");
        input.target = 21;
        input.storage = VoxelStorageMode::Compressed;
        core::AsyncProgress progress;
        std::atomic<bool> cancel{true};
        if (bakeLayer(device,input,cancel,progress)) throw std::runtime_error("Published cancelled layer");
        cancel = false;
        auto work = std::async(std::launch::async,bakeLayer,device,input,std::cref(cancel),std::ref(progress));
        std::vector<std::vector<uint32_t>> reference;
        for (unsigned l=0; l<SVO_MAX_LODS; ++l) {
            readPages(live, {{0,0,0,l,0,0}});
            reference.emplace_back(samples.begin(),samples.begin()+volume);
        }
        auto asset = work.get();
        if (!asset || asset->source->header().storage != VoxelStorageMode::Compressed ||
            !input.matches(scene)) throw std::runtime_error("Bake validation failed");
        scene.get<core::VoxelSphereComponent>(subject).radius += 1;
        if (input.matches(scene)) throw std::runtime_error("Accepted obsolete bake");
        scene.clear();
        auto frozen = [&](uint64_t id) {
            auto e = scene.create();
            scene.emplace<core::UUIDComponent>(e,core::UUIDComponent{id});
            scene.emplace<core::VoxelLayerComponent>(e).source = core::VoxelLayerSource::Frozen;
        };
        frozen(21);
        scene.ctx().insert_or_assign(LayerSet{asset});
        live.refresh(scene);
        for (unsigned l=0; l<SVO_MAX_LODS; ++l) {
            readPages(live, {{0,0,0,l,0,0}});
            for (unsigned y=0;y<32;++y) for (unsigned z=0;z<32;++z) for (unsigned x=0;x<32;++x)
                expect(0,x,y,z,reference[l][x+33*z+1089*y]);
        }
        auto cutter = std::make_shared<LayerAsset>();
        cutter->path = fixture.directory / "cut.voxel";
        RawLayerWriter cut(cutter->path,live.config(),22,"Cut");
        cut.setBlend(core::VoxelBlendMode::Subtract,0,1);
        cut.setStorage(VoxelStorageMode::Compressed);
        expected.fill(0);
        expected[16*1024+16*32] = 254;
        cut.add({1,0,0,0,0,0},expected.data());
        cut.finish();
        cutter->source = std::make_shared<RawLayer>(cutter->path,live.config(),22);
        if (!cutter->source->preflight()) throw std::runtime_error("Invalid compressed cutter");
        frozen(22);
        scene.ctx().insert_or_assign(LayerSet{cutter,asset});
        if (live.refresh(scene).isEmpty()) throw std::runtime_error("Missing overlap invalidation");
        readPages(live,pair);
        expect(0,32,16,16,0);
        expect(1,0,16,16,0);
        // The cutter starts at x=32. The previous cell retains the original saturated byte.
        expect(0,31,16,16,reference.front()[31+33*16+1089*16]);
        // Replace a layer stack between staging and upload. The new scene
        // can reuse the same slot without keeping the old snapshot alive.
        uint64_t revision;
        if (!live.stage(pair.front(),revision,true,true)) throw std::runtime_error("Layer staging failed");
        scene.clear();
        if (live.refresh(scene).isEmpty()) throw std::runtime_error("Layer removal did not invalidate");
        readPages(live, pair);
        expect(0,31,16,16,0);
        std::puts("DX12 concurrent compressed bake: 360448 reference samples, "
                  "overlapping subtraction across seam, cancellation and supersession passed");
        std::puts("DX12 procedural GPU density passed (five CSG modes, 5445 face comparisons, "
                  "movement, sparse occupancy, filtered LOD1, deletion)");
    }
}

int main(int argc, char** argv) try {
    core::Logger::init();
    ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) debug->EnableDebugLayer();
    ComPtr<ID3D12Device> device;
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) return 77;
    validate(device.Get(), argc == 2 && std::strcmp(argv[1],"--hybrid-only") == 0);
    if (debug) {
        ComPtr<ID3D12InfoQueue> info;
        check(device.As(&info));
        for (UINT64 i = 0; i != info->GetNumStoredMessages(); ++i) {
            SIZE_T size = 0;
            check(info->GetMessage(i, nullptr, &size));
            std::vector<uint8_t> bytes(size);
            auto* msg = reinterpret_cast<D3D12_MESSAGE*>(bytes.data());
            check(info->GetMessage(i, msg, &size));
            if (msg->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
                throw std::runtime_error(msg->pDescription);
        }
        std::puts("Debug layer reported no errors");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

#include "graph/Runtime.h"
#include "graph/Material.h"
#include "graph/Images.h"
#include "graph/Dxc.h"
#include "graph/Render.h"
#include "core/logger.h"
#include "core/renderContracts.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "rhi/pipeline/pipelineManager.h"
#include "rhi/resources/gpuTexture.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <future>
#include <sstream>

namespace sg {
namespace {
namespace fs=std::filesystem;
using namespace std::chrono_literals;
using Clock=std::chrono::steady_clock;
using std::string;
using Device=rhi::graphicsDevice;
using List=rhi::d3d12CommandList;
using PSO=Microsoft::WRL::ComPtr<ID3D12PipelineState>;

void require(bool ok,const string& text) {if(!ok) throw std::runtime_error(text);}
template<class T> using Ptr=std::shared_ptr<T>;
struct Texture {
    Image data;
    rhi::gpuTexture gpu;
};
using Textures=std::map<string,Ptr<Texture>>;

struct Pipeline {
    string source,status;
    PSO pso;
};
struct Binding {
    Ptr<Pipeline> shader;
    Textures images;
    std::vector<Value> values;
    int mode=0;
    bool reused=false;
};
struct Draft {
    Preview ui;
    Graph graph;
    int mode=-1;
    bool requested=false,dirty=true;
    string fingerprint;
    Clock::time_point changedAt{};
    Product product;
    std::future<Binding> worker;
    Ptr<Binding> live;
    uint64_t serial=0,ticket=0,revision=0;
};
struct Buffer {
    rhi::gpuBuffer resource;
    rhi::bindlessIndex view;
    rhi::bindlessRegistry* registry=nullptr;
    ~Buffer() {if(registry && view.isValid()) registry->free(view);}
    unsigned write(Device& d,const Binding& binding) {
        const size_t bytes=binding.values.size()*sizeof(Value);
        if(!resource.isValid() || resource.getSize()<bytes) {
            if(registry && view.isValid()) registry->free(view);
            resource.destroy();
            size_t capacity=std::max(size_t(4096),bytes);
            require(resource.create(d.getAllocator(),capacity,D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ),"Allocating graph parameters");
            registry=d.getRegistry();
            view=registry->allocate();
            D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
            desc.Format=DXGI_FORMAT_R32_TYPELESS;
            desc.ViewDimension=D3D12_SRV_DIMENSION_BUFFER;
            desc.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            desc.Buffer.NumElements=unsigned(capacity/4);
            desc.Buffer.Flags=D3D12_BUFFER_SRV_FLAG_RAW;
            d.getNativeDevice()->CreateShaderResourceView(resource.getNative(),&desc,registry->getCpuHandle(view));
        }
        if(bytes) {
            std::memcpy(resource.map(),binding.values.data(),bytes);
            resource.unmap();
        }
        return view.index;
    }
};
constexpr unsigned side=384;
struct Frame {
    // The allocator ring has already waited for this slot's prior submission.
    Ptr<Binding> terrain,preview;
    Buffer page,screen;
    std::vector<Ptr<rhi::gpuBuffer>> staging;
    std::vector<Ptr<Texture>> uploads;
    rhi::gpuBuffer readback;
    string captured;
};
struct Runtime {
    Registry library;
    Clock::time_point next{};
    Draft land,preview;
    std::map<unsigned,Frame> frames;
    rhi::gpuTexture output;
    unsigned pageIndex=0;
    int geometry=1,channel=0;
    bool visible=false;
    string shown,path="assets/materials/Mountain.isograph";
    std::map<Path,fs::file_time_type> stamps;
    std::map<string,std::weak_ptr<Texture>> images;
    std::map<string,std::weak_ptr<Pipeline>> pipelines;
};
std::unique_ptr<Runtime> state;
Runtime& runtime() {
    if(!state) state=std::make_unique<Runtime>();
    return *state;
}

void upload(Device& d,List& list,Frame& frame,Texture& texture) {
    auto& image=texture.data;
    auto& gpu=texture.gpu;
    const UINT count=UINT(image.levels.size());
    require(gpu.createTexture2DWithViews(d.getNativeDevice(),d.getAllocator(),d.getRegistry(),nullptr,
        image.width,image.height,image.srgb?DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:DXGI_FORMAT_R8G8B8A8_UNORM,
        false,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_FLAG_NONE,nullptr,UINT16(count)),
        "Cannot allocate source texture");
    auto desc=gpu.getNative()->GetDesc();
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> layout(count);
    UINT64 size;
    d.getNativeDevice()->GetCopyableFootprints(&desc,0,count,0,layout.data(),nullptr,nullptr,&size);
    auto buffer=std::make_shared<rhi::gpuBuffer>();
    require(buffer->create(d.getAllocator(),size,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ),
            "Cannot allocate texture upload");
    frame.staging.push_back(buffer);
    auto* dst=static_cast<uint8_t*>(buffer->map());
    for(UINT i=0;i<count;i++) {
        const auto& fp=layout[i].Footprint;
        for(UINT y=0;y<fp.Height;y++)
            std::memcpy(dst+layout[i].Offset+y*fp.RowPitch,&image.levels[i][y*fp.Width*4],fp.Width*4);
        D3D12_TEXTURE_COPY_LOCATION to{},from{};
        to.pResource=gpu.getNative();to.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;to.SubresourceIndex=i;
        from.pResource=buffer->getNative();from.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        from.PlacedFootprint=layout[i];
        list.getGraphicsCommandList()->CopyTextureRegion(&to,0,0,0,&from,nullptr);
    }
    buffer->unmap();
    list.transitionBarrier(&gpu,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    image.levels.clear();
}

string signature(const Graph& g) {
    string result;
    auto add=[&](const string& s){result+=s;result+='\0';};
    add(g.root);add(g.output);
    for(auto& n:g.nodes) {
        add(n.id);add(n.type);
        for(auto& [p,v]:n.values) {add(p);result.append(reinterpret_cast<const char*>(v.data()),sizeof v);}
        for(auto& [p,v]:n.textures) {add(p);add(v);}
    }
    for(auto& e:g.edges) {add(e.from);add(e.output);add(e.to);add(e.input);}
    return result;
}

void refresh(Runtime& r) {
    auto now=Clock::now();
    if(now<r.next) return;
    r.next=now+450ms;
    std::vector<Path> paths{"shaders/nodes","assets/nodes"};
    if(auto* p=std::getenv("ISOLITH_NODE_PATH")) {
        std::istringstream input(p);
        for(string path;std::getline(input,path,';');) if(!path.empty()) paths.emplace_back(path);
    }
    // Weak references pin neither old shader revisions nor texture resources.
    for(auto i=r.pipelines.begin();i!=r.pipelines.end();)
        if(i->second.expired()) i=r.pipelines.erase(i); else ++i;
    for(auto i=r.images.begin();i!=r.images.end();)
        if(i->second.expired()) i=r.images.erase(i); else ++i;
    auto latest=discover(paths);
    const bool libraryChange=latest.sources!=r.library.sources || latest.diagnostics!=r.library.diagnostics;
    if(libraryChange) r.library=std::move(latest);
    for(auto* draft:{&r.preview,&r.land}) {
        if(libraryChange) draft->dirty=true;
        if(draft->live && !draft->worker.valid()) {
            for(auto& [id,t]:draft->live->images)
                if(changed(t->data)) {draft->dirty=true;break;}
        }
    }
    if(r.land.requested) {
        for(auto& [p,stamp]:r.stamps) {
            std::error_code ec;
            if(fs::last_write_time(p,ec)!=stamp) r.land.dirty=true;
        }
    }
}
void fail(Draft& d,const string& detail) {
    d.ui.error=detail;
    d.ui.pending=false;
    d.ui.status=d.live?"Using previous shader":"No valid shader";
    LOG_ERROR("[Graph] {}",detail);
}
bool same(const Product& a,const Product& b) {
    if(a.source!=b.source || a.slots.size()!=b.slots.size()) return false;
    for(size_t i=0;i<a.slots.size();i++)
        if(a.slots[i].value!=b.slots[i].value || a.slots[i].texture!=b.slots[i].texture) return false;
    return true;
}
Binding build(Product p,int mode,Ptr<Pipeline> shader,Textures images,ID3D12Device* dev,ID3D12RootSignature* root) {
    const bool reused=bool(shader);
    if(!shader) {
        shader=std::make_shared<Pipeline>();
        shader->source=p.source;
        auto code=compile(p.source);
        shader->status=code.status;
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature=root;
        desc.CS={code.dxil.data(),code.dxil.size()};
        require(SUCCEEDED(dev->CreateComputePipelineState(&desc,IID_PPV_ARGS(&shader->pso))),"Graph PSO creation failed");
    }
    Binding result;
    result.shader=shader;result.mode=mode;result.reused=reused;
    for(auto& s:p.slots) {
        result.values.push_back(s.value);
        if(s.texture.empty() || result.images.count(s.texture)) continue;
        Ptr<Texture> texture=images[s.texture];
        if(!texture) {
            texture=std::make_shared<Texture>();
            try {texture->data=decode(s.texture);}
            catch(const std::exception& e){throw std::runtime_error(s.node+"."+s.port+": "+s.texture+" "+e.what());}
        }
        result.images[s.texture]=texture;
    }
    return result;
}

void update(Runtime& r,Draft& d,Device& dev,rhi::PipelineManager& pm,List& list,Frame& frame) {
    if(!d.requested) return;
    if(d.dirty) {
        d.changedAt=Clock::now();
        d.dirty=false;
        try {
            if(d.mode>=0) {
                r.stamps.clear();
                auto watch=[&](const Path& p) {
                    std::error_code ec;
                    r.stamps[p]=fs::last_write_time(p,ec);
                };
                watch(r.path);
                watch(baseGraph(r.path));
                d.graph=loadAsset(r.path);
            }
            auto next=generateMaterial(d.graph,r.library,d.mode);
            bool stale=false;
            if(d.live && !d.worker.valid())
                for(auto& [id,t]:d.live->images) stale|=changed(t->data);
            if(!same(next,d.product)||!d.ui.error.empty()||stale) {
                d.product=std::move(next);
                d.ui.source=d.product.source;
                d.ui.pending=true;
                d.ui.error.clear();
                d.ui.status="building";
                ++d.serial;
            }
        } catch(const std::exception& e) {
            ++d.serial;fail(d,e.what());
        }
    }
    if(d.worker.valid() && d.worker.wait_for(0ms)==std::future_status::ready) {
        try {
            auto binding=std::make_shared<Binding>(d.worker.get());
            if(d.ticket==d.serial) {
                // Keep new resources alive even if an upload later in this list fails.
                for(auto& [uri,tex]:binding->images) {
                    if(!tex->gpu.isValid()) {
                        frame.uploads.push_back(tex);
                        upload(dev,list,frame,*tex);
                    }
                    r.images[uri]=tex;
                }
                for(size_t i=0;i<d.product.slots.size();i++) {
                    auto& slot=d.product.slots[i];
                    if(!slot.texture.empty()) binding->values[i][0]=float(binding->images.at(slot.texture)->gpu.getSrv().index);
                }
                auto& shader=*binding->shader;
                r.pipelines[shader.source]=binding->shader;
                auto key=std::to_string(std::hash<string>{}(shader.source));
                const auto dt=std::chrono::duration<double,std::milli>(Clock::now()-d.changedAt).count();
                auto detail=binding->reused ? "reused PSO "+std::to_string(dt)+" ms to publish" :
                    shader.status.substr(0,shader.status.find('\n'));
                d.ui.status="ready "+key+" "+std::to_string(++d.revision)+" "+detail;
                d.ui.pending=false;
                d.live=std::move(binding);
                LOG_INFO("[Graph] {} mode={} parameters={}",d.ui.status,d.mode,d.live->values.size());
            }
        } catch(const std::exception& e) {if(d.ticket==d.serial) fail(d,e.what());}
    }
    if(d.ui.pending && !d.worker.valid()) {
        d.ticket=d.serial;
        auto shader=r.pipelines[d.product.source].lock();
        Textures textures;
        for(auto& slot:d.product.slots) if(!slot.texture.empty()&&!textures.count(slot.texture)) {
            auto texture=r.images[slot.texture].lock();
            if(texture && !changed(texture->data)) textures[slot.texture]=texture;
        }
        d.worker=std::async(std::launch::async,build,d.product,d.mode,shader,std::move(textures),
            dev.getNativeDevice(),pm.getGlobalRootSignature());
    }
}
void capture(Device& dev,List& list,Frame& f,rhi::gpuTexture& output,const string& status) {
    if(!f.readback.isValid())
        require(f.readback.create(dev.getAllocator(),side*side*4,D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST),"Graph test readback");
    list.transitionBarrier(&output,D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION src{},dst{};
    src.pResource=output.getNative();src.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dst.pResource=f.readback.getNative();dst.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Footprint={DXGI_FORMAT_R8G8B8A8_UNORM,side,side,1,side*4};
    list.getGraphicsCommandList()->CopyTextureRegion(&dst,0,0,0,&src,nullptr);
    f.captured=status;
}
void retire(Frame& f) {
    if(!f.captured.empty()) {
        const auto* pixels=static_cast<const char*>(f.readback.mapForRead(side*side*4));
        if(pixels) {
            std::ofstream("graph-preview.rgba",std::ios::binary).write(pixels,side*side*4);
            f.readback.unmapAfterRead();
            std::ofstream("graph-preview.txt")<<f.captured<<'\n';
        }
        f.captured.clear();
    }
    f.staging.clear();f.uploads.clear();
    f.preview.reset();f.terrain.reset();
}
} // namespace

void render(Device& dev,rhi::PipelineManager& manager,rhi::dynamicBufferManager& buffers,List& list,unsigned index) {
    auto& r=runtime();
    auto& frame=r.frames[index];
    retire(frame);
    try {
        if(r.land.requested||r.visible) refresh(r);
        update(r,r.land,dev,manager,list,frame);
        frame.terrain=r.land.live;
        if(frame.terrain) r.pageIndex=frame.page.write(dev,*frame.terrain);
        if(!r.visible) return;
        r.visible=false;
        auto& d=r.preview;
        update(r,d,dev,manager,list,frame);
        if(!d.live || d.ui.pending || !d.ui.error.empty()) return;
        const auto shown=d.ui.status+" "+std::to_string(r.geometry)+" "+std::to_string(r.channel);
        if(r.shown==shown) return;
        frame.preview=d.live;
        auto& output=r.output;
        if(!output.isValid()) require(output.createTexture2DWithViews(dev.getNativeDevice(),dev.getAllocator(),
            dev.getRegistry(),nullptr,side,side,DXGI_FORMAT_R8G8B8A8_UNORM,true),"Cannot create graph preview");
        renderer::LightingData light{};
        light.graphViews.x=frame.screen.write(dev,*d.live);
        auto cb=buffers.allocate(index,sizeof light);
        std::memcpy(cb.cpuAddress,&light,sizeof light);
        list.getGraphicsCommandList()->SetComputeRootSignature(manager.getGlobalRootSignature());
        list.bindComputeBindlessHeaps(dev.getRegistry()->getHeap());
        list.setComputeRootConstantBufferView(3,cb.gpuAddress);
        list.transitionBarrier(&output,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list.setPipelineState(d.live->shader->pso.Get());
        const unsigned args[]={unsigned(r.geometry),unsigned(r.channel),output.getUav().index,0};
        list.pushComputeConstants(args);
        list.dispatch(side/8,side/8,1);
        if(std::getenv("ISOLITH_GRAPH_TEST")) capture(dev,list,frame,output,shown);
        list.transitionBarrier(&output,D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        d.ui.image=dev.getRegistry()->getGpuHandle(output.getSrv()).ptr;
        r.shown=shown;
    } catch(const std::exception& e) {
        LOG_ERROR("[Graph render] {}",e.what());
        r.preview.ui.error=e.what();
        if(!frame.terrain) r.pageIndex=0;
    }
}
void shutdown() {state.reset();}
const Registry& registry() {auto& r=runtime();if(!r.next.time_since_epoch().count()) refresh(r);return r.library;}
const Preview& preview(const Graph& g,int geometry,int channel) {
    auto& r=runtime();
    auto& d=r.preview;
    d.requested=true;
    r.visible=true;
    r.geometry=geometry;r.channel=channel;
    auto key=signature(g);
    if(d.fingerprint!=key) {
        d.fingerprint=std::move(key);
        d.graph=g;d.dirty=true;
    }
    return d.ui;
}
void variant(bool authored,bool p7a) {
    auto& d=runtime().land;
    int mode=int(authored)+2*int(p7a);
    if(mode!=d.mode) {d.mode=mode;d.dirty=true;}
    d.requested=true;
}
ID3D12PipelineState* bakePSO(bool authored,bool p7a) {
    auto& r=runtime();
    auto& live=r.land.live;
    if(!live || live->mode!=int(authored)+2*int(p7a)) return nullptr;
    return live->shader->pso.Get();
}
uint64_t revision() {return runtime().land.revision;}
unsigned parameters() {return runtime().pageIndex;}
void assign(const string& path) {
    auto& r=runtime();
    if(r.path!=path) {r.path=path;r.land.dirty=true;}
}
string assigned() {return runtime().path;}
void apply(const string& path) {
    auto& r=runtime();
    if(r.path==path || r.stamps.count(Path(path))) r.land.dirty=true;
}
}


// Editor-only offscreen rasterization. No render-graph readback or changes to
// the terrain descriptor heap. Staging is confined to explicit bake/preview.
#include "editor/vegetationAsset.h"
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace editor::flora {
namespace {
using Microsoft::WRL::ComPtr;
const char source[]=R"(
cbuffer Fit : register(b0) {
    float c,s,invRadius,center;
    float invHalfHeight,cutoff,scale,topDown;
    float4 plant; // x, z, cos, sin
    float4 footprint; // center x/z, inverse half width/depth
    uint patchIndex;
};
struct V { float4 position:SV_Position; float4 nt:NORMAL; float2 uv:TEXCOORD; float4 color:COLOR; };
V vs(float4 p:POSITION,float3 n:NORMAL,float2 uv:TEXCOORD,float4 color:COLOR) {
    V v;
    p.xz=plant.xy+scale*(plant.z*p.xz+plant.w*float2(-p.z,p.x));
    p.y*=scale;
    n.xz=plant.z*n.xz+plant.w*float2(-n.z,n.x);
    if(topDown) {
        float2 xz=(p.xz-footprint.xy)*footprint.zw;
        v.position=float4(xz.x,-xz.y,.5-.5*(p.y-center)*invHalfHeight,1);
        v.nt=float4(n,p.w);
    } else {
        v.position=float4((c*p.x-s*p.z)*invRadius,(p.y-center)*invHalfHeight,
                       .5-.5*(s*p.x+c*p.z)*invRadius,1);
        v.nt=float4(c*n.x-s*n.z,n.y,s*n.x+c*n.z,p.w);
    }
    v.uv=uv; v.color=color;
    return v;
}
Texture2D<float4> tex:register(t0);
SamplerState filterTex:register(s0);
struct Targets { float4 color:SV_Target0; float4 nt:SV_Target1; float depth:SV_Target2; };
Targets ps(V v,uint triangleIndex:SV_PrimitiveID) {
    Targets t;
    float4 material=tex.Sample(filterTex,v.uv);
    t.color=v.color*material;
    if(topDown) {
        // Independent subpixel coverage for overlapping cards. A rejected
        // sample leaves the depth test open for lower blades.
        uint2 coord=uint2(v.position.xy);
        uint key=coord.x+4096*coord.y+patchIndex*0x9e3779b9u+triangleIndex*0x85ebca6bu;
        key^=key>>16; key*=0x7feb352du; key^=key>>15;
        key*=0x846ca68bu; key^=key>>16;
        clip(t.color.a-((key&65535)+.5)/65536);
        t.color=float4(t.color.rgb/max(material.a,1e-8),1);
    } else clip(t.color.a-cutoff);
    float3 normal=v.nt.xyz;
    normal=dot(normal,normal)>1e-8 ? normalize(normal) : (topDown ? float3(0,1,0) : float3(0,0,1));
    if((topDown ? normal.y : normal.z)<0) normal=-normal;
    t.nt=float4(normal*.5+.5,v.nt.w);
    t.depth=v.position.z;
    return t;
}
)";
void verify(HRESULT hr) {
    if(FAILED(hr)) throw std::runtime_error("Billboard GPU operation failed ("+std::to_string(hr)+").");
}
ComPtr<ID3DBlob> compile(const char* entry,const char* profile) {
    ComPtr<ID3DBlob> code,errors;
    auto hr=D3DCompile(source,sizeof(source)-1,"Distribution Baker",nullptr,nullptr,entry,profile,
        D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&code,&errors);
    if(FAILED(hr) && errors) throw std::runtime_error(static_cast<const char*>(errors->GetBufferPointer()));
    verify(hr);
    return code;
}
struct Baker {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    ComPtr<ID3D11InputLayout> layout;
    ComPtr<ID3D11RasterizerState> raster;
    ComPtr<ID3D11SamplerState> filter;
    Baker() {
        verify(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_HARDWARE,nullptr,0,nullptr,0,D3D11_SDK_VERSION,
            &device,nullptr,&ctx));
        auto vert=compile("vs","vs_5_0"),pixel=compile("ps","ps_5_0");
        verify(device->CreateVertexShader(vert->GetBufferPointer(),vert->GetBufferSize(),nullptr,&vs));
        verify(device->CreatePixelShader(pixel->GetBufferPointer(),pixel->GetBufferSize(),nullptr,&ps));
        const D3D11_INPUT_ELEMENT_DESC elements[]={
            {"POSITION",0,DXGI_FORMAT_R32G32B32A32_FLOAT,0,0},
            {"NORMAL",0,DXGI_FORMAT_R32G32B32_FLOAT,0,16},
            {"TEXCOORD",0,DXGI_FORMAT_R32G32_FLOAT,0,32},
            {"COLOR",0,DXGI_FORMAT_R8G8B8A8_UNORM,0,40}};
        verify(device->CreateInputLayout(elements,4,vert->GetBufferPointer(),vert->GetBufferSize(),&layout));
        D3D11_RASTERIZER_DESC rs{};
        rs.FillMode=D3D11_FILL_SOLID; rs.CullMode=D3D11_CULL_NONE; rs.DepthClipEnable=TRUE;
        verify(device->CreateRasterizerState(&rs,&raster));
        D3D11_SAMPLER_DESC ss{};
        ss.Filter=D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        ss.AddressU=ss.AddressV=ss.AddressW=D3D11_TEXTURE_ADDRESS_CLAMP;
        ss.ComparisonFunc=D3D11_COMPARISON_NEVER;
        verify(device->CreateSamplerState(&ss,&filter));
    }
    ComPtr<ID3D11Texture2D> image(UINT w,UINT h,DXGI_FORMAT fmt,UINT bind,const void* initial=nullptr) {
        D3D11_TEXTURE2D_DESC desc{w,h,1,1,fmt,{1,0},bind?D3D11_USAGE_DEFAULT:D3D11_USAGE_STAGING,
                                bind,bind?0u:UINT(D3D11_CPU_ACCESS_READ),0};
        D3D11_SUBRESOURCE_DATA sub{initial,w*(fmt==DXGI_FORMAT_R32G32B32A32_FLOAT ? 16u : 4u),0};
        ComPtr<ID3D11Texture2D> result;
        verify(device->CreateTexture2D(&desc,initial?&sub:nullptr,&result));
        return result;
    }
    ComPtr<ID3D11Buffer> buffer(UINT bytes,UINT bind,const void* data) {
        D3D11_BUFFER_DESC desc{bytes,D3D11_USAGE_DEFAULT,bind};
        D3D11_SUBRESOURCE_DATA sub{data,0,0};
        ComPtr<ID3D11Buffer> result;
        verify(device->CreateBuffer(&desc,data?&sub:nullptr,&result));
        return result;
    }
    template<class T> void read(ID3D11Texture2D* tex,std::vector<T>& dst) {
        static_assert(sizeof(T)==4);
        D3D11_TEXTURE2D_DESC desc;
        tex->GetDesc(&desc);
        auto tmp=image(desc.Width,desc.Height,desc.Format,0);
        ctx->CopyResource(tmp.Get(),tex);
        dst.resize(size_t(desc.Width)*desc.Height);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        verify(ctx->Map(tmp.Get(),0,D3D11_MAP_READ,0,&mapped));
        for(UINT y=0;y<desc.Height;y++)
            std::memcpy(dst.data()+size_t(y)*desc.Width,
                static_cast<uint8_t*>(mapped.pData)+size_t(y)*mapped.RowPitch,desc.Width*4);
        ctx->Unmap(tmp.Get(),0);
    }
};
Model capture(const Model& src,int res,int views,float yaw,float cutoff,bool crossed,
              const std::vector<footprint::Instance>& instances,Footprint* top=nullptr) {
    if(src.vertices.empty() || res<32 || res>(top ? 512*footprint::samples : 512) || views<1 || views>16)
        throw std::runtime_error("Select a mesh and 1-16 views at 32-512 px.");
    static Baker gpu;
    auto* ctx=gpu.ctx.Get();
    auto* device=gpu.device.Get();
    ctx->ClearState();
    Model out;
    out.width=res*views; out.height=res;
    auto bounds=footprint::fit(src,instances);
    float radius=std::max(.0001f,bounds.radius),lo=bounds.y0,hi=bounds.y1;
    float center=(hi+lo)*.5f,half=std::max(.0001f,(hi-lo)*.5f);
    radius*=1.04f; half*=1.04f;
    ComPtr<ID3D11Texture2D> images[3];
    ComPtr<ID3D11RenderTargetView> targets[3];
    const float clear[4]{};
    for(int i=0;i<3;i++) {
        images[i]=gpu.image(out.width,out.height,i==2?DXGI_FORMAT_R32_FLOAT:DXGI_FORMAT_R8G8B8A8_UNORM,
                            D3D11_BIND_RENDER_TARGET);
        verify(device->CreateRenderTargetView(images[i].Get(),nullptr,&targets[i]));
        ctx->ClearRenderTargetView(targets[i].Get(),clear);
    }
    auto depth=gpu.image(out.width,out.height,DXGI_FORMAT_D32_FLOAT,D3D11_BIND_DEPTH_STENCIL);
    ComPtr<ID3D11DepthStencilView> dsv;
    verify(device->CreateDepthStencilView(depth.Get(),nullptr,&dsv));
    ctx->ClearDepthStencilView(dsv.Get(),D3D11_CLEAR_DEPTH,1,0);
    ID3D11RenderTargetView* mrt[]={targets[0].Get(),targets[1].Get(),targets[2].Get()};
    ctx->OMSetRenderTargets(3,mrt,dsv.Get());
    ComPtr<ID3D11Texture2D> texture;
    if(top) {
        // Bilinear interpolation must see premultiplied linear texels.
        std::vector<std::array<float,4>> rgba;
        rgba.reserve(src.albedo.size());
        for(auto color:src.albedo) {
            float a=float(color>>24)/255.f;
            rgba.push_back({(color&255)*a/255,((color>>8)&255)*a/255,((color>>16)&255)*a/255,a});
        }
        texture=gpu.image(src.width,src.height,DXGI_FORMAT_R32G32B32A32_FLOAT,D3D11_BIND_SHADER_RESOURCE,rgba.data());
    } else texture=gpu.image(src.width,src.height,DXGI_FORMAT_R8G8B8A8_UNORM,D3D11_BIND_SHADER_RESOURCE,src.albedo.data());
    ComPtr<ID3D11ShaderResourceView> srv;
    verify(device->CreateShaderResourceView(texture.Get(),nullptr,&srv));
    auto vb=gpu.buffer(UINT(src.vertices.size()*sizeof(Vertex)),D3D11_BIND_VERTEX_BUFFER,src.vertices.data());
    struct Fit {
        float c,s,invRadius,center,invHalfHeight,cutoff,scale,topDown;
        float x,z,cosine,sine,centerX,centerZ,invWidth,invDepth;
        uint32_t instance,pad[3];
    };
    static_assert(sizeof(Fit)==80);
    auto cb=gpu.buffer(sizeof(Fit),D3D11_BIND_CONSTANT_BUFFER,nullptr);
    UINT stride=sizeof(Vertex),offset=0;
    ctx->IASetVertexBuffers(0,1,vb.GetAddressOf(),&stride,&offset);
    ctx->IASetInputLayout(gpu.layout.Get());
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(gpu.vs.Get(),nullptr,0);
    ctx->PSSetShader(gpu.ps.Get(),nullptr,0);
    ctx->VSSetConstantBuffers(0,1,cb.GetAddressOf());
    ctx->PSSetConstantBuffers(0,1,cb.GetAddressOf());
    ctx->PSSetShaderResources(0,1,srv.GetAddressOf());
    ctx->PSSetSamplers(0,1,gpu.filter.GetAddressOf());
    ctx->RSSetState(gpu.raster.Get());
    for(int i=0;i<views;i++) {
        float a=yaw+DirectX::XM_2PI*i/views;
        D3D11_VIEWPORT viewport{float(i*res),0,float(res),float(res),0,1};
        ctx->RSSetViewports(1,&viewport);
        uint32_t id=0;
        for(auto& t:instances) {
            Fit fit{std::cos(a),std::sin(a),1/radius,center,1/half,cutoff,t.scale,top?1.f:0.f,
                    t.x,t.z,t.c,t.s,top?top->centerX:0,top?top->centerZ:0,
                    top?2/top->width:0,top?2/top->depth:0,id++,{}};
            ctx->UpdateSubresource(cb.Get(),0,nullptr,&fit,0,0);
            ctx->Draw(UINT(src.vertices.size()),0);
        }
    }
    ctx->ClearState();
    gpu.read(images[0].Get(),out.albedo);
    gpu.read(images[1].Get(),out.normalTint);
    gpu.read(images[2].Get(),out.depth);
    if(top) return out;
    for(int plane=0;plane<=(crossed?1:0);plane++) {
        for(int i:{0,1,3,0,3,2}) {
            float u=float(i&1),v=float(i>>1),x=(2*u-1)*radius;
            out.vertices.push_back({plane?0:x,center+(2*v-1)*half,plane?-x:0,1,
                float(plane),0,float(1-plane),0,u,1-v,0xffffffffu,0});
        }
    }
    return out;
}
}

Model rasterize(const Model& src,int res,int views,float yaw,float cutoff,bool crossed) {
    return capture(src,res,views,yaw,cutoff,crossed,{footprint::Instance{}});
}
Model previewPatch(const Document& d,float yaw) {
    return capture(transform(d).lod[0],128,1,yaw,d.asset.cutoff,false,footprint::patch(d.recipe));
}
Footprint captureFootprint(const Document& d) {
    auto asset=transform(d);
    auto& src=asset.lod[0];
    auto instances=footprint::patch(d.recipe);
    auto result=footprint::frame(footprint::fit(src,instances),d.recipe);
    auto pixels=capture(src,d.recipe.resolution*footprint::samples,1,0,0,false,instances,&result);
    for(int size=d.recipe.resolution;size;size/=2)
        result.mips.push_back(footprint::reduce(pixels,size));
    return result;
}
} // namespace editor::flora
